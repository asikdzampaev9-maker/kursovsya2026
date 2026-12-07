# Конфигурация проекта для прогнозирования волатильности

# Параметры данных
TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'JPM', 'BAC']
START_DATE = '2018-01-01'
END_DATE = '2024-12-31'

# Параметры временных рядов
SEQUENCE_LENGTH = 60  # Длина временного окна (дней)
TRAIN_TEST_SPLIT = 0.8  # Доля обучающей выборки

# Параметры волатильности
VOLATILITY_WINDOW = 20  # Окно для расчета волатильности (дней)
ANNUALIZATION_FACTOR = 252  # Количество торговых дней в году

# Параметры моделей
ARIMA_MAX_P = 3
ARIMA_MAX_D = 2
ARIMA_MAX_Q = 3

# Параметры CNN+LSTM
CNN_FILTERS = [64, 128]
CNN_KERNEL_SIZE = 3
LSTM_UNITS = [100, 50]
DROPOUT_RATE = 0.3
DENSE_UNITS = 50
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 20

# Параметры сентимент-анализа
SENTIMENT_MODEL = 'ProsusAI/finbert'  # Или 'vader' для быстрого анализа
NEWS_API_KEY = 'YOUR_API_KEY_HERE'  # Замените на реальный ключ

# Признаки для моделирования
FEATURES = [
    'Close', 'Volume', 'Returns', 'Volatility',
    'SMA_20', 'SMA_50', 'RSI', 'MACD',
    'sentiment_mean', 'sentiment_std', 'news_count'
]

TARGET = 'target'  # Волатильность на следующий день

# Пути
DATA_RAW_PATH = 'data/raw'
DATA_PROCESSED_PATH = 'data/processed'
MODELS_PATH = 'data/models'
RESULTS_PATH = 'results'

# Визуализация
PLOT_DPI = 300
FIGURE_SIZE = (14, 6)
