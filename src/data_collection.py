"""
Модуль для сбора финансовых данных и новостей
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

try:
    from newsapi import NewsApiClient
    NEWSAPI_AVAILABLE = True
except ImportError:
    NEWSAPI_AVAILABLE = False
    print("⚠️ newsapi-python не установлен. Сбор новостей будет недоступен.")

import config


class PriceDataCollector:
    """Класс для сбора и предобработки данных о ценах акций"""
    
    def __init__(self, tickers: List[str], start_date: str, end_date: str):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        
    def download_price_data(self, ticker: str) -> pd.DataFrame:
        """Загрузка исторических данных для одного тикера"""
        try:
            print(f"📥 Загрузка данных для {ticker}...")
            df = yf.download(ticker, start=self.start_date, end=self.end_date, progress=False)
            
            if df.empty:
                print(f"❌ Нет данных для {ticker}")
                return None
                
            print(f"✅ Загружено {len(df)} записей для {ticker}")
            return df
        except Exception as e:
            print(f"❌ Ошибка при загрузке {ticker}: {e}")
            return None
    
    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Вычисление доходностей"""
        df['Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        return df
    
    def compute_volatility(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Вычисление исторической волатильности"""
        df['Volatility'] = df['Returns'].rolling(window=window).std() * np.sqrt(config.ANNUALIZATION_FACTOR)
        
        # Альтернативно: Parkinson's volatility
        df['Parkinson_Vol'] = np.sqrt(
            (np.log(df['High'] / df['Low'])**2) / (4 * np.log(2))
        ) * np.sqrt(config.ANNUALIZATION_FACTOR)
        
        return df
    
    def compute_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Вычисление технических индикаторов"""
        
        # Скользящие средние
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        df['MACD'] = df['Close'].ewm(span=12, adjust=False).mean() - df['Close'].ewm(span=26, adjust=False).mean()
        df['Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        df['BB_Std'] = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + 2 * df['BB_Std']
        df['BB_Lower'] = df['BB_Middle'] - 2 * df['BB_Std']
        
        return df
    
    def process_ticker(self, ticker: str, save: bool = True) -> pd.DataFrame:
        """Полная обработка данных для одного тикера"""
        
        # Загрузка
        df = self.download_price_data(ticker)
        if df is None:
            return None
        
        # Сохранение сырых данных
        if save:
            os.makedirs(config.DATA_RAW_PATH, exist_ok=True)
            df.to_csv(f'{config.DATA_RAW_PATH}/{ticker}.csv')
        
        # Вычисление производных признаков
        df = self.compute_returns(df)
        df = self.compute_volatility(df, window=config.VOLATILITY_WINDOW)
        df = self.compute_technical_indicators(df)
        
        # Удаление NaN
        df.dropna(inplace=True)
        
        # Сохранение обработанных данных
        if save:
            os.makedirs(config.DATA_PROCESSED_PATH, exist_ok=True)
            df.to_csv(f'{config.DATA_PROCESSED_PATH}/{ticker}_processed.csv')
        
        print(f"✅ Обработка {ticker} завершена. Итого записей: {len(df)}")
        return df
    
    def process_all(self) -> Dict[str, pd.DataFrame]:
        """Обработка всех тикеров"""
        results = {}
        for ticker in self.tickers:
            df = self.process_ticker(ticker)
            if df is not None:
                results[ticker] = df
        
        print(f"\n✅ Обработано {len(results)} из {len(self.tickers)} тикеров")
        return results


class NewsDataCollector:
    """Класс для сбора новостей через API"""
    
    def __init__(self, api_key: str):
        if not NEWSAPI_AVAILABLE:
            raise ImportError("Установите newsapi-python: pip install newsapi-python")
        
        self.api_key = api_key
        self.newsapi = NewsApiClient(api_key=api_key)
    
    def fetch_news_for_company(self, company_name: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Загрузка новостей для компании"""
        
        all_articles = []
        current_date = datetime.strptime(start_date, '%Y-%m-%d')
        end_date_obj = datetime.strptime(end_date, '%Y-%m-%d')
        
        print(f"📰 Загрузка новостей для {company_name}...")
        
        while current_date < end_date_obj:
            next_date = current_date + timedelta(days=30)
            
            try:
                articles = self.newsapi.get_everything(
                    q=company_name,
                    from_param=current_date.strftime('%Y-%m-%d'),
                    to=next_date.strftime('%Y-%m-%d'),
                    language='en',
                    sort_by='relevancy',
                    page_size=100
                )
                
                if articles['status'] == 'ok':
                    all_articles.extend(articles['articles'])
                    print(f"  📄 {current_date.strftime('%Y-%m')}: {len(articles['articles'])} новостей")
                
            except Exception as e:
                print(f"  ⚠️ Ошибка при загрузке: {e}")
            
            current_date = next_date
            time.sleep(1)  # Rate limiting
        
        if not all_articles:
            print(f"❌ Новости для {company_name} не найдены")
            return pd.DataFrame()
        
        df = pd.DataFrame(all_articles)
        df['publishedAt'] = pd.to_datetime(df['publishedAt'])
        df = df.sort_values('publishedAt')
        
        print(f"✅ Загружено {len(df)} новостей для {company_name}")
        return df
    
    def save_news(self, df: pd.DataFrame, ticker: str):
        """Сохранение новостей"""
        os.makedirs(config.DATA_RAW_PATH, exist_ok=True)
        df.to_csv(f'{config.DATA_RAW_PATH}/{ticker}_news.csv', index=False)
        print(f"💾 Новости сохранены в {ticker}_news.csv")


def main():
    """Основная функция для тестирования"""
    
    print("=" * 60)
    print("СБОР ДАННЫХ О ЦЕНАХ АКЦИЙ")
    print("=" * 60)
    
    # Сбор данных о ценах
    collector = PriceDataCollector(
        tickers=config.TICKERS,
        start_date=config.START_DATE,
        end_date=config.END_DATE
    )
    
    price_data = collector.process_all()
    
    # Пример: показать статистику по первому тикеру
    if price_data:
        ticker = list(price_data.keys())[0]
        df = price_data[ticker]
        print(f"\n📊 Статистика для {ticker}:")
        print(df[['Close', 'Returns', 'Volatility', 'RSI']].describe())
    
    print("\n" + "=" * 60)
    print("СБОР НОВОСТЕЙ (опционально)")
    print("=" * 60)
    
    # Сбор новостей (если есть API ключ)
    if config.NEWS_API_KEY != 'YOUR_API_KEY_HERE' and NEWSAPI_AVAILABLE:
        news_collector = NewsDataCollector(api_key=config.NEWS_API_KEY)
        
        company_mapping = {
            'AAPL': 'Apple',
            'MSFT': 'Microsoft',
            'GOOGL': 'Google'
        }
        
        for ticker, company in list(company_mapping.items())[:1]:  # Только первая компания для теста
            news_df = news_collector.fetch_news_for_company(
                company_name=company,
                start_date=config.START_DATE,
                end_date=config.END_DATE
            )
            if not news_df.empty:
                news_collector.save_news(news_df, ticker)
    else:
        print("⚠️ Пропускаем сбор новостей (API ключ не настроен)")
    
    print("\n✅ СБОР ДАННЫХ ЗАВЕРШЕН!")


if __name__ == "__main__":
    main()
