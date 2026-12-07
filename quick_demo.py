"""
Быстрый запуск без сбора новостей (только данные о ценах)
Подходит для демонстрации и тестирования
"""

import os
import sys
sys.path.append(os.path.dirname(__file__))

from main import *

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
    
    input("Нажмите Enter для продолжения...")
    
    # Создание директорий
    create_directories()
    
    # Шаг 1: Сбор данных о ценах
    print("\n" + "="*70)
    print("ШАГ 1/5: Сбор данных о ценах")
    print("="*70)
    step1_collect_price_data([ticker])
    
    # Шаг 2: Создание пустых данных о сентименте
    print("\n" + "="*70)
    print("ШАГ 2/5: Подготовка данных о сентименте")
    print("="*70)
    print("⚠️ Пропускаем реальный сбор новостей")
    print("   Создаем нулевые значения для демонстрации")
    merge_price_and_sentiment(ticker)
    
    # Шаг 3: Подготовка данных
    print("\n" + "="*70)
    print("ШАГ 3/5: Подготовка данных для моделирования")
    print("="*70)
    data = step3_prepare_data(ticker)
    
    # Шаг 4: Обучение моделей
    print("\n" + "="*70)
    print("ШАГ 4/5: Обучение моделей")
    print("="*70)
    print("⏳ Это может занять несколько минут...")
    arima_results, cnn_lstm_results = step4_train_models(data, ticker)
    
    # Шаг 5: Оценка
    print("\n" + "="*70)
    print("ШАГ 5/5: Оценка и сравнение моделей")
    print("="*70)
    evaluation_results = step5_evaluate_models(
        arima_results, cnn_lstm_results, data, ticker
    )
    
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
