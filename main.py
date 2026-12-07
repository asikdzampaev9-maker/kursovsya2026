"""
Главный файл для запуска полного пайплайна прогнозирования волатильности
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Добавление src в путь
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import config
from src.data_collection import PriceDataCollector
from src.sentiment_analysis import process_news_sentiment, merge_price_and_sentiment
from src.preprocessing import prepare_data_for_modeling
from src.models.arima_model import train_arima_model
from src.models.cnn_lstm_model import train_cnn_lstm_model
from src.evaluation import evaluate_and_compare


def create_directories():
    """Создание необходимых директорий"""
    directories = [
        config.DATA_RAW_PATH,
        config.DATA_PROCESSED_PATH,
        config.MODELS_PATH,
        config.RESULTS_PATH
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✅ Директории созданы")


def step1_collect_price_data(tickers: list = None):
    """Шаг 1: Сбор данных о ценах акций"""
    
    print("\n" + "="*70)
    print("ШАГ 1: СБОР ДАННЫХ О ЦЕНАХ АКЦИЙ")
    print("="*70)
    
    if tickers is None:
        tickers = config.TICKERS
    
    collector = PriceDataCollector(
        tickers=tickers,
        start_date=config.START_DATE,
        end_date=config.END_DATE
    )
    
    price_data = collector.process_all()
    
    print(f"\n✅ Шаг 1 завершен. Обработано {len(price_data)} тикеров")
    
    return price_data


def step2_collect_and_analyze_news(tickers: list = None, method: str = 'vader'):
    """Шаг 2: Сбор и анализ тональности новостей"""
    
    print("\n" + "="*70)
    print("ШАГ 2: СБОР И АНАЛИЗ ТОНАЛЬНОСТИ НОВОСТЕЙ")
    print("="*70)
    
    if tickers is None:
        tickers = config.TICKERS
    
    # Проверка наличия API ключа
    if config.NEWS_API_KEY == 'YOUR_API_KEY_HERE':
        print("⚠️ NEWS_API_KEY не настроен. Пропускаем сбор новостей.")
        print("   Создаем нулевые значения сентимента для моделирования.")
        
        # Создаем пустые файлы sentiment для продолжения работы
        for ticker in tickers:
            merge_price_and_sentiment(ticker)
        
        print(f"\n✅ Шаг 2 завершен (без реальных новостей)")
        return
    
    # Сбор и анализ новостей
    for ticker in tickers:
        print(f"\n--- Обработка {ticker} ---")
        
        try:
            # Анализ тональности
            daily_sentiment = process_news_sentiment(ticker, method=method)
            
            # Объединение с ценами
            if not daily_sentiment.empty:
                merge_price_and_sentiment(ticker)
            
        except Exception as e:
            print(f"⚠️ Ошибка при обработке {ticker}: {e}")
            # Создаем нулевые значения
            merge_price_and_sentiment(ticker)
    
    print(f"\n✅ Шаг 2 завершен")


def step3_prepare_data(ticker: str):
    """Шаг 3: Подготовка данных для моделирования"""
    
    print("\n" + "="*70)
    print(f"ШАГ 3: ПОДГОТОВКА ДАННЫХ ДЛЯ МОДЕЛИРОВАНИЯ ({ticker})")
    print("="*70)
    
    data = prepare_data_for_modeling(ticker)
    
    print(f"\n✅ Шаг 3 завершен")
    
    return data


def step4_train_models(data: dict, ticker: str):
    """Шаг 4: Обучение моделей"""
    
    print("\n" + "="*70)
    print(f"ШАГ 4: ОБУЧЕНИЕ МОДЕЛЕЙ ({ticker})")
    print("="*70)
    
    # Обучение ARIMA
    print("\n--- Обучение ARIMA ---")
    arima_results = train_arima_model(
        train_data=data['arima_train'],
        test_data=data['arima_test'],
        ticker=ticker
    )
    
    # Обучение CNN+LSTM
    print("\n--- Обучение CNN+LSTM ---")
    cnn_lstm_results = train_cnn_lstm_model(
        X_train=data['X_train'],
        y_train=data['y_train'],
        X_test=data['X_test'],
        y_test=data['y_test'],
        ticker=ticker
    )
    
    print(f"\n✅ Шаг 4 завершен")
    
    return arima_results, cnn_lstm_results


def step5_evaluate_models(arima_results: dict, cnn_lstm_results: dict,
                         data: dict, ticker: str):
    """Шаг 5: Оценка и сравнение моделей"""
    
    print("\n" + "="*70)
    print(f"ШАГ 5: ОЦЕНКА И СРАВНЕНИЕ МОДЕЛЕЙ ({ticker})")
    print("="*70)
    
    # Подготовка данных для оценки
    arima_eval_data = {
        'y_true': data['arima_test'],
        'predictions': arima_results['predictions']
    }
    
    cnn_lstm_eval_data = {
        'y_true': data['y_test_original'],
        'predictions': cnn_lstm_results['predictions']
    }
    
    # Даты тестовой выборки
    test_dates = data['test_df'].index
    
    # Оценка
    evaluation_results = evaluate_and_compare(
        arima_results=arima_eval_data,
        cnn_lstm_results=cnn_lstm_eval_data,
        preprocessor=data['preprocessor'],
        test_dates=test_dates,
        ticker=ticker
    )
    
    print(f"\n✅ Шаг 5 завершен")
    
    return evaluation_results


def run_full_pipeline(ticker: str = 'AAPL', collect_data: bool = True):
    """
    Запуск полного пайплайна для одного тикера
    
    Args:
        ticker: Тикер компании
        collect_data: Если False, использует уже собранные данные
    """
    
    print("\n" + "="*70)
    print(f"🚀 ЗАПУСК ПОЛНОГО ПАЙПЛАЙНА ДЛЯ {ticker}")
    print("="*70)
    
    # Создание директорий
    create_directories()
    
    if collect_data:
        # Шаг 1: Сбор данных о ценах
        step1_collect_price_data([ticker])
        
        # Шаг 2: Сбор и анализ новостей
        step2_collect_and_analyze_news([ticker], method='vader')
    else:
        print("\n⚠️ Пропускаем сбор данных, используем существующие файлы")
    
    # Шаг 3: Подготовка данных
    data = step3_prepare_data(ticker)
    
    # Шаг 4: Обучение моделей
    arima_results, cnn_lstm_results = step4_train_models(data, ticker)
    
    # Шаг 5: Оценка моделей
    evaluation_results = step5_evaluate_models(
        arima_results, cnn_lstm_results, data, ticker
    )
    
    print("\n" + "="*70)
    print(f"🎉 ПАЙПЛАЙН ДЛЯ {ticker} ЗАВЕРШЕН!")
    print("="*70)
    
    # Итоговая статистика
    print(f"\n📊 ИТОГОВЫЕ РЕЗУЛЬТАТЫ:")
    print(f"\n{evaluation_results['comparison_df'].to_string(index=False)}")
    
    return {
        'data': data,
        'arima_results': arima_results,
        'cnn_lstm_results': cnn_lstm_results,
        'evaluation_results': evaluation_results
    }


def run_multiple_tickers(tickers: list = None, collect_data: bool = True):
    """
    Запуск пайплайна для нескольких тикеров
    
    Args:
        tickers: Список тикеров
        collect_data: Если False, использует уже собранные данные
    """
    
    if tickers is None:
        tickers = config.TICKERS
    
    print("\n" + "="*70)
    print(f"🚀 ЗАПУСК ПАЙПЛАЙНА ДЛЯ {len(tickers)} ТИКЕРОВ")
    print(f"   Тикеры: {', '.join(tickers)}")
    print("="*70)
    
    # Создание директорий
    create_directories()
    
    if collect_data:
        # Шаг 1: Сбор данных о ценах для всех тикеров
        step1_collect_price_data(tickers)
        
        # Шаг 2: Сбор и анализ новостей для всех тикеров
        step2_collect_and_analyze_news(tickers, method='vader')
    
    # Обработка каждого тикера
    all_results = {}
    
    for ticker in tickers:
        print(f"\n{'#'*70}")
        print(f"# ОБРАБОТКА: {ticker}")
        print(f"{'#'*70}")
        
        try:
            # Шаг 3-5 для каждого тикера
            data = step3_prepare_data(ticker)
            arima_results, cnn_lstm_results = step4_train_models(data, ticker)
            evaluation_results = step5_evaluate_models(
                arima_results, cnn_lstm_results, data, ticker
            )
            
            all_results[ticker] = {
                'data': data,
                'arima_results': arima_results,
                'cnn_lstm_results': cnn_lstm_results,
                'evaluation_results': evaluation_results
            }
            
            print(f"\n✅ {ticker} завершен успешно")
            
        except Exception as e:
            print(f"\n❌ Ошибка при обработке {ticker}: {e}")
            import traceback
            traceback.print_exc()
    
    # Общая таблица сравнения
    print("\n" + "="*70)
    print("📊 ОБЩИЕ РЕЗУЛЬТАТЫ ПО ВСЕМ ТИКЕРАМ")
    print("="*70)
    
    import pandas as pd
    summary_data = []
    
    for ticker, results in all_results.items():
        comp_df = results['evaluation_results']['comparison_df']
        
        for _, row in comp_df.iterrows():
            summary_data.append({
                'Ticker': ticker,
                'Model': row['Model'],
                'MAE': row['MAE'],
                'RMSE': row['RMSE'],
                'MAPE': row['MAPE'],
                'R²': row['R²']
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(f"\n{summary_df.to_string(index=False)}")
    
    # Сохранение общей таблицы
    summary_df.to_csv(f'{config.RESULTS_PATH}/summary_all_tickers.csv', index=False)
    print(f"\n💾 Общая таблица сохранена: summary_all_tickers.csv")
    
    print("\n" + "="*70)
    print("🎉 ВСЕ ТИКЕРЫ ОБРАБОТАНЫ!")
    print("="*70)
    
    return all_results


def main():
    """Главная функция"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='Прогнозирование волатильности фондового рынка')
    parser.add_argument('--ticker', type=str, default='AAPL', 
                       help='Тикер для обработки (по умолчанию: AAPL)')
    parser.add_argument('--all', action='store_true',
                       help='Обработать все тикеры из config.TICKERS')
    parser.add_argument('--no-collect', action='store_true',
                       help='Не собирать данные, использовать существующие')
    
    args = parser.parse_args()
    
    collect_data = not args.no_collect
    
    if args.all:
        # Обработка всех тикеров
        results = run_multiple_tickers(collect_data=collect_data)
    else:
        # Обработка одного тикера
        results = run_full_pipeline(ticker=args.ticker, collect_data=collect_data)
    
    print("\n" + "="*70)
    print("✅ ПРОГРАММА ЗАВЕРШЕНА УСПЕШНО!")
    print("="*70)
    print(f"\n📂 Результаты сохранены в:")
    print(f"   - Модели: {config.MODELS_PATH}")
    print(f"   - Графики и метрики: {config.RESULTS_PATH}")


if __name__ == "__main__":
    main()
