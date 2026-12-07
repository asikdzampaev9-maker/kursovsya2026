"""
Быстрый запуск без сбора новостей (только данные о ценах)
Подходит для демонстрации и тестирования
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Добавить родительскую директорию в путь
sys.path.insert(0, os.path.dirname(__file__))

import config
from src.data_collection import PriceDataCollector
from src.preprocessing import DataPreprocessor
from src.models.arima_model import ARIMAModel
from src.models.cnn_lstm_model import CNNLSTMModel
from src.evaluation import ModelEvaluator


def create_directories():
    """Создание необходимых директорий"""
    for path in [config.DATA_RAW_PATH, config.DATA_PROCESSED_PATH, 
                 config.MODELS_PATH, config.RESULTS_PATH]:
        os.makedirs(path, exist_ok=True)
    print("✅ Директории созданы")


def collect_price_data(ticker):
    """Сбор данных о ценах"""
    print(f"\n📊 Загрузка данных для {ticker}...")
    collector = PriceDataCollector()
    df = collector.download_stock_data(
        ticker=ticker,
        start_date=config.START_DATE,
        end_date=config.END_DATE
    )
    
    if df is None or df.empty:
        raise ValueError(f"Не удалось загрузить данные для {ticker}")
    
    # Сохранить
    df.to_csv(os.path.join(config.DATA_RAW_PATH, f"{ticker}_prices.csv"))
    print(f"✅ Загружено {len(df)} записей")
    
    return df


def prepare_data(ticker):
    """Подготовка данных для обучения"""
    print(f"\n🔧 Подготовка данных...")
    
    # Загрузить данные о ценах
    price_file = os.path.join(config.DATA_RAW_PATH, f"{ticker}_prices.csv")
    df = pd.read_csv(price_file, index_col=0, parse_dates=True)
    
    # Добавить нулевые сентименты (для быстрой демонстрации)
    df['sentiment_vader'] = 0.0
    df['sentiment_finbert'] = 0.0
    
    # Препроцессинг
    preprocessor = DataPreprocessor(sequence_length=config.SEQUENCE_LENGTH)
    
    # Создать последовательности
    X_train, X_test, y_train, y_test, scaler = preprocessor.create_sequences(
        df, 
        target_col='Volatility',
        feature_cols=['Close', 'Volume', 'Returns', 'Volatility',
                     'SMA_20', 'SMA_50', 'RSI', 'MACD',
                     'sentiment_vader', 'sentiment_finbert'],
        train_size=config.TRAIN_SIZE
    )
    
    # Сохранить
    processed_file = os.path.join(config.DATA_PROCESSED_PATH, f"{ticker}_processed.csv")
    df.to_csv(processed_file)
    
    print(f"✅ Данные подготовлены:")
    print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'df': df
    }


def train_arima(data, ticker):
    """Обучение модели ARIMA"""
    print(f"\n🤖 Обучение ARIMA...")
    
    arima = ARIMAModel()
    df = data['df']
    
    # Разделить данные
    split_idx = int(len(df) * config.TRAIN_SIZE)
    train_data = df['Volatility'][:split_idx]
    test_data = df['Volatility'][split_idx:]
    
    # Обучить
    arima.fit(train_data)
    
    # Прогноз
    predictions = arima.forecast(steps=len(test_data))
    
    # Сохранить модель
    model_file = os.path.join(config.MODELS_PATH, f"{ticker}_arima.pkl")
    arima.save_model(model_file)
    
    print(f"✅ ARIMA обучена")
    
    return {
        'model': arima,
        'predictions': predictions,
        'actual': test_data.values
    }


def train_cnn_lstm(data, ticker):
    """Обучение модели CNN+LSTM"""
    print(f"\n🧠 Обучение CNN+LSTM...")
    
    model = CNNLSTMModel(
        input_shape=(data['X_train'].shape[1], data['X_train'].shape[2]),
        output_dim=1
    )
    
    # Обучить
    history = model.train(
        data['X_train'], 
        data['y_train'],
        validation_split=0.2,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        verbose=1
    )
    
    # Прогноз
    predictions_scaled = model.predict(data['X_test'])
    predictions = data['scaler'].inverse_transform(predictions_scaled.reshape(-1, 1)).flatten()
    actual = data['scaler'].inverse_transform(data['y_test'].reshape(-1, 1)).flatten()
    
    # Сохранить модель
    model_file = os.path.join(config.MODELS_PATH, f"{ticker}_cnn_lstm.h5")
    model.save_model(model_file)
    
    print(f"✅ CNN+LSTM обучена")
    
    return {
        'model': model,
        'predictions': predictions,
        'actual': actual,
        'history': history
    }


def evaluate_models(arima_results, cnn_lstm_results, ticker):
    """Оценка и сравнение моделей"""
    print(f"\n📊 Оценка моделей...")
    
    evaluator = ModelEvaluator(save_path=config.RESULTS_PATH)
    
    # Оценить ARIMA
    arima_metrics = evaluator.calculate_metrics(
        arima_results['actual'],
        arima_results['predictions'],
        model_name='ARIMA'
    )
    
    # Оценить CNN+LSTM
    cnn_lstm_metrics = evaluator.calculate_metrics(
        cnn_lstm_results['actual'],
        cnn_lstm_results['predictions'],
        model_name='CNN+LSTM'
    )
    
    # Сравнение
    comparison_df = evaluator.compare_models(
        {'ARIMA': arima_metrics, 'CNN+LSTM': cnn_lstm_metrics}
    )
    
    # Сохранить
    comparison_file = os.path.join(config.RESULTS_PATH, f"{ticker}_model_comparison.csv")
    comparison_df.to_csv(comparison_file, index=False)
    
    # Визуализация
    print(f"\n📈 Создание графиков...")
    
    # График прогнозов ARIMA
    evaluator.plot_predictions(
        arima_results['actual'],
        arima_results['predictions'],
        title=f'ARIMA: Прогноз волатильности {ticker}',
        save_name=f'{ticker}_arima_predictions.png'
    )
    
    # График прогнозов CNN+LSTM
    evaluator.plot_predictions(
        cnn_lstm_results['actual'],
        cnn_lstm_results['predictions'],
        title=f'CNN+LSTM: Прогноз волатильности {ticker}',
        save_name=f'{ticker}_cnn_lstm_predictions.png'
    )
    
    # Сравнение моделей
    evaluator.plot_model_comparison(
        arima_results['actual'],
        {
            'ARIMA': arima_results['predictions'],
            'CNN+LSTM': cnn_lstm_results['predictions']
        },
        title=f'Сравнение моделей для {ticker}',
        save_name=f'{ticker}_model_comparison.png'
    )
    
    # График обучения CNN+LSTM
    evaluator.plot_training_history(
        cnn_lstm_results['history'],
        save_name=f'{ticker}_training_history.png'
    )
    
    # Сравнение метрик
    evaluator.plot_metrics_comparison(
        comparison_df,
        save_name=f'{ticker}_metrics_comparison.png'
    )
    
    print(f"✅ Графики сохранены в {config.RESULTS_PATH}/")
    
    return {
        'comparison_df': comparison_df,
        'arima_metrics': arima_metrics,
        'cnn_lstm_metrics': cnn_lstm_metrics
    }


def quick_demo(ticker='AAPL'):
    """
    Быстрая демонстрация на одном тикере без сбора новостей
    
    Args:
        ticker: Тикер компании (по умолчанию AAPL)
    """
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║  БЫСТРАЯ ДЕМОНСТРАЦИЯ ПРОГНОЗИРОВАНИЯ ВОЛАТИЛЬНОСТИ         ║
║                                                              ║
║  Тикер: {ticker:50s}║
║  Режим: Без сбора новостей (быстрый старт)                 ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    print("⚡ Это упрощенная версия для быстрого тестирования")
    print("   Для полного пайплайна с новостями используйте: python main.py\n")
    
    # Создание директорий
    create_directories()
    
    # Шаг 1: Сбор данных о ценах
    print("\n" + "="*70)
    print("ШАГ 1/5: Сбор данных о ценах")
    print("="*70)
    price_df = collect_price_data(ticker)
    
    # Шаг 2: Подготовка данных
    print("\n" + "="*70)
    print("ШАГ 2/5: Подготовка данных для моделирования")
    print("="*70)
    data = prepare_data(ticker)
    
    # Шаг 3: Обучение ARIMA
    print("\n" + "="*70)
    print("ШАГ 3/5: Обучение модели ARIMA")
    print("="*70)
    arima_results = train_arima(data, ticker)
    
    # Шаг 4: Обучение CNN+LSTM
    print("\n" + "="*70)
    print("ШАГ 4/5: Обучение модели CNN+LSTM")
    print("="*70)
    print("⏳ Это может занять несколько минут...")
    cnn_lstm_results = train_cnn_lstm(data, ticker)
    
    # Шаг 5: Оценка
    print("\n" + "="*70)
    print("ШАГ 5/5: Оценка и сравнение моделей")
    print("="*70)
    evaluation_results = evaluate_models(arima_results, cnn_lstm_results, ticker)
    
    # Итоги
    print("\n" + "="*70)
    print("🎉 ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА!")
    print("="*70)
    
    print(f"\n📊 РЕЗУЛЬТАТЫ:")
    print(evaluation_results['comparison_df'].to_string(index=False))
    
    print(f"\n📂 Файлы сохранены в:")
    print(f"   • Модели: {config.MODELS_PATH}/")
    print(f"   • Графики: {config.RESULTS_PATH}/")
    print(f"   • Данные: {config.DATA_PROCESSED_PATH}/")
    
    print(f"\n💡 Для полного анализа с новостями:")
    print(f"   1. Получите API ключ: https://newsapi.org/")
    print(f"   2. Добавьте в config.py: NEWS_API_KEY = 'ваш_ключ'")
    print(f"   3. Запустите: python main.py --ticker {ticker}")
    
    return {
        'data': data,
        'arima_results': arima_results,
        'cnn_lstm_results': cnn_lstm_results,
        'evaluation_results': evaluation_results
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Быстрая демонстрация')
    parser.add_argument('--ticker', type=str, default='AAPL',
                       help='Тикер компании (по умолчанию: AAPL)')
    
    args = parser.parse_args()
    
    try:
        results = quick_demo(ticker=args.ticker)
        print("\n✅ Программа завершена успешно!")
    except KeyboardInterrupt:
        print("\n\n⚠️ Программа прервана пользователем")
    except Exception as e:
        print(f"\n\n❌ Произошла ошибка: {e}")
        import traceback
        traceback.print_exc()
