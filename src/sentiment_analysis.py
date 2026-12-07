"""
Модуль для анализа тональности новостей
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

# NLP библиотеки
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("⚠️ NLTK не установлен")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("⚠️ vaderSentiment не установлен")

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ transformers не установлен")

import config


class SentimentAnalyzer:
    """Класс для анализа тональности новостей"""
    
    def __init__(self, method: str = 'vader'):
        """
        Инициализация анализатора
        
        Args:
            method: 'vader' или 'finbert'
        """
        self.method = method
        
        if method == 'vader':
            if not VADER_AVAILABLE:
                raise ImportError("Установите vaderSentiment: pip install vaderSentiment")
            self.analyzer = SentimentIntensityAnalyzer()
            print("✅ Инициализирован VADER Sentiment Analyzer")
            
        elif method == 'finbert':
            if not TRANSFORMERS_AVAILABLE:
                raise ImportError("Установите transformers: pip install transformers torch")
            
            print("📥 Загрузка модели FinBERT...")
            self.tokenizer = AutoTokenizer.from_pretrained(config.SENTIMENT_MODEL)
            self.model = AutoModelForSequenceClassification.from_pretrained(config.SENTIMENT_MODEL)
            self.model.eval()
            print("✅ Модель FinBERT загружена")
        else:
            raise ValueError("Метод должен быть 'vader' или 'finbert'")
    
    @staticmethod
    def preprocess_text(text: str) -> str:
        """Предобработка текста"""
        if pd.isna(text) or not text:
            return ""
        
        # Приведение к нижнему регистру
        text = text.lower()
        
        # Удаление URL
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        
        # Удаление email
        text = re.sub(r'\S+@\S+', '', text)
        
        # Удаление специальных символов (оставляем буквы и пробелы)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Удаление множественных пробелов
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def analyze_vader(self, text: str) -> float:
        """Анализ тональности с помощью VADER"""
        if not text:
            return 0.0
        
        scores = self.analyzer.polarity_scores(text)
        return scores['compound']  # От -1 (негативно) до +1 (позитивно)
    
    def analyze_finbert(self, text: str) -> float:
        """Анализ тональности с помощью FinBERT"""
        if not text:
            return 0.0
        
        # Токенизация
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        
        # Предсказание
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # FinBERT выдает: [negative, neutral, positive]
        # Преобразуем в скор от -1 до +1
        sentiment_score = probs[0][2].item() - probs[0][0].item()
        
        return sentiment_score
    
    def analyze_text(self, text: str) -> float:
        """Анализ тональности (выбор метода автоматически)"""
        processed_text = self.preprocess_text(text)
        
        if self.method == 'vader':
            return self.analyze_vader(processed_text)
        elif self.method == 'finbert':
            return self.analyze_finbert(processed_text)
    
    def analyze_dataframe(self, df: pd.DataFrame, text_column: str = 'full_text') -> pd.DataFrame:
        """Анализ тональности для всего датафрейма"""
        
        print(f"🔍 Анализ тональности {len(df)} текстов...")
        
        # Создание полного текста из title и description
        if 'title' in df.columns and 'description' in df.columns:
            df['full_text'] = df['title'].fillna('') + ' ' + df['description'].fillna('')
        
        # Анализ тональности
        df['sentiment_score'] = df[text_column].apply(self.analyze_text)
        
        print(f"✅ Анализ завершен. Средний сентимент: {df['sentiment_score'].mean():.3f}")
        
        return df
    
    def aggregate_daily_sentiment(self, df: pd.DataFrame, date_column: str = 'publishedAt') -> pd.DataFrame:
        """Агрегация тональности по дням"""
        
        # Преобразование в дату
        df['date'] = pd.to_datetime(df[date_column]).dt.date
        
        # Агрегация
        daily_sentiment = df.groupby('date').agg({
            'sentiment_score': ['mean', 'std', 'min', 'max', 'count']
        }).reset_index()
        
        # Переименование колонок
        daily_sentiment.columns = ['date', 'sentiment_mean', 'sentiment_std', 
                                     'sentiment_min', 'sentiment_max', 'news_count']
        
        # Заполнение NaN в std (когда только одна новость за день)
        daily_sentiment['sentiment_std'].fillna(0, inplace=True)
        
        # Преобразование обратно в datetime
        daily_sentiment['date'] = pd.to_datetime(daily_sentiment['date'])
        
        print(f"📊 Агрегировано {len(daily_sentiment)} дней с новостями")
        
        return daily_sentiment


def process_news_sentiment(ticker: str, method: str = 'vader') -> pd.DataFrame:
    """
    Обработка новостей и анализ тональности для одного тикера
    
    Args:
        ticker: Тикер компании
        method: Метод анализа ('vader' или 'finbert')
    
    Returns:
        DataFrame с дневной агрегацией тональности
    """
    
    # Загрузка новостей
    news_file = f'{config.DATA_RAW_PATH}/{ticker}_news.csv'
    
    try:
        news_df = pd.read_csv(news_file)
        print(f"📰 Загружено {len(news_df)} новостей для {ticker}")
    except FileNotFoundError:
        print(f"❌ Файл с новостями не найден: {news_file}")
        return pd.DataFrame()
    
    # Инициализация анализатора
    analyzer = SentimentAnalyzer(method=method)
    
    # Анализ тональности
    news_df = analyzer.analyze_dataframe(news_df)
    
    # Агрегация по дням
    daily_sentiment = analyzer.aggregate_daily_sentiment(news_df)
    
    # Сохранение результатов
    output_file = f'{config.DATA_PROCESSED_PATH}/{ticker}_sentiment.csv'
    daily_sentiment.to_csv(output_file, index=False)
    print(f"💾 Сентимент сохранен в {output_file}")
    
    return daily_sentiment


def merge_price_and_sentiment(ticker: str) -> pd.DataFrame:
    """
    Объединение данных о ценах и сентименте
    
    Args:
        ticker: Тикер компании
    
    Returns:
        Объединенный DataFrame
    """
    
    # Загрузка данных о ценах
    price_file = f'{config.DATA_PROCESSED_PATH}/{ticker}_processed.csv'
    price_df = pd.read_csv(price_file, parse_dates=['Date'], index_col='Date')
    
    # Загрузка данных о сентименте
    sentiment_file = f'{config.DATA_PROCESSED_PATH}/{ticker}_sentiment.csv'
    
    try:
        sentiment_df = pd.read_csv(sentiment_file, parse_dates=['date'])
        sentiment_df.set_index('date', inplace=True)
    except FileNotFoundError:
        print(f"⚠️ Файл с сентиментом не найден. Создаем нулевые значения.")
        sentiment_df = pd.DataFrame({
            'sentiment_mean': 0.0,
            'sentiment_std': 0.0,
            'news_count': 0
        }, index=price_df.index)
    
    # Объединение
    combined_df = price_df.join(sentiment_df, how='left')
    
    # Заполнение пропусков (дни без новостей)
    combined_df['sentiment_mean'].fillna(0, inplace=True)
    combined_df['sentiment_std'].fillna(0, inplace=True)
    combined_df['sentiment_min'].fillna(0, inplace=True)
    combined_df['sentiment_max'].fillna(0, inplace=True)
    combined_df['news_count'].fillna(0, inplace=True)
    
    # Сохранение
    output_file = f'{config.DATA_PROCESSED_PATH}/{ticker}_combined.csv'
    combined_df.to_csv(output_file)
    print(f"✅ Объединенные данные сохранены в {output_file}")
    
    return combined_df


def main():
    """Основная функция для тестирования"""
    
    print("=" * 60)
    print("АНАЛИЗ ТОНАЛЬНОСТИ НОВОСТЕЙ")
    print("=" * 60)
    
    # Тестирование на одном тикере
    ticker = 'AAPL'
    
    # Анализ с VADER (быстрее)
    print(f"\n📊 Обработка {ticker} с методом VADER...")
    daily_sentiment = process_news_sentiment(ticker, method='vader')
    
    if not daily_sentiment.empty:
        print(f"\n📈 Статистика сентимента:")
        print(daily_sentiment[['sentiment_mean', 'news_count']].describe())
    
    # Объединение с ценами
    print(f"\n🔗 Объединение с данными о ценах...")
    combined_df = merge_price_and_sentiment(ticker)
    
    print(f"\n✅ Итоговый датасет: {combined_df.shape}")
    print(combined_df[['Close', 'Volatility', 'sentiment_mean', 'news_count']].tail())


if __name__ == "__main__":
    main()
