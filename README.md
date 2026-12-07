# Прогнозирование волатильности фондового рынка с использованием CNN+LSTM и анализа новостей

Проект для курсовой работы на тему: **"Исследование гибридных архитектур (CNN + LSTM) для мультивариативного прогнозирования волатильности фондового рынка с учетом новостного фона"**

## 📋 Описание

Данный проект реализует полный пайплайн для прогнозирования волатильности фондового рынка:

1. **Сбор данных о ценах акций** через Yahoo Finance API
2. **Сбор новостей** через NewsAPI (опционально)
3. **Анализ тональности новостей** с использованием VADER или FinBERT
4. **Обучение моделей**:
   - Классическая модель ARIMA
   - Гибридная нейросетевая архитектура CNN+LSTM
5. **Сравнительный анализ** качества прогнозирования

## 🏗️ Структура проекта

```
volatility_forecasting/
│
├── data/
│   ├── raw/              # Сырые данные (цены, новости)
│   ├── processed/        # Обработанные данные
│   └── models/           # Сохраненные модели
│
├── src/
│   ├── data_collection.py      # Сбор данных о ценах
│   ├── sentiment_analysis.py   # Анализ тональности новостей
│   ├── preprocessing.py        # Предобработка данных
│   ├── models/
│   │   ├── arima_model.py     # Модель ARIMA
│   │   └── cnn_lstm_model.py  # Модель CNN+LSTM
│   └── evaluation.py           # Оценка и визуализация
│
├── notebooks/            # Jupyter notebooks для экспериментов
├── results/              # Результаты (графики, метрики)
│
├── config.py             # Конфигурация проекта
├── main.py               # Главный файл для запуска
├── requirements.txt      # Зависимости
└── README.md            # Данный файл
```

## 🚀 Быстрый старт

### Вариант 1: GUI с одной кнопкой (рекомендуется для начинающих) 🖱️

**Графический интерфейс** - запуск в 1 клик:

```bash
# Установить зависимости
pip install -r requirements.txt

# Запустить GUI
python gui_launcher.py
```

**Создать EXE для Windows или .app для macOS:**

Читайте подробную инструкцию: [`GUI_INSTRUCTIONS.md`](GUI_INSTRUCTIONS.md)

**Быстро:**
- Windows: запустите `build_windows.bat`
- macOS: запустите `./build_macos.sh`

Получите готовый файл с двойным кликом для запуска!

---

### Вариант 2: Командная строка (для опытных пользователей) 💻

#### 1. Установка зависимостей

```bash
# Создание виртуального окружения (рекомендуется)
python3 -m venv venv
source venv/bin/activate  # На Windows: venv\Scripts\activate

# Установка зависимостей
pip install -r requirements.txt

# Загрузка данных для NLTK (для sentiment analysis)
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### 2. Настройка конфигурации

Отредактируйте `config.py`:

- **Тикеры**: Список компаний для анализа
- **Даты**: Период данных
- **API ключи**: Добавьте свой ключ от NewsAPI (опционально)
- **Параметры моделей**: Гиперпараметры нейросети

```python
# config.py
TICKERS = ['AAPL', 'MSFT', 'GOOGL']
START_DATE = '2018-01-01'
END_DATE = '2024-12-31'
NEWS_API_KEY = 'YOUR_API_KEY_HERE'  # Получить: https://newsapi.org/
```

### 3. Запуск пайплайна

#### Вариант 1: Обработка одного тикера

```bash
python main.py --ticker AAPL
```

#### Вариант 2: Обработка всех тикеров из config

```bash
python main.py --all
```

#### Вариант 3: Использование существующих данных (без повторного сбора)

```bash
python main.py --ticker AAPL --no-collect
```

### 4. Поэтапный запуск (для отладки)

```python
from main import *

# Создание директорий
create_directories()

# Шаг 1: Сбор данных о ценах
step1_collect_price_data(['AAPL'])

# Шаг 2: Анализ новостей (можно пропустить)
step2_collect_and_analyze_news(['AAPL'], method='vader')

# Шаг 3: Подготовка данных
data = step3_prepare_data('AAPL')

# Шаг 4: Обучение моделей
arima_results, cnn_lstm_results = step4_train_models(data, 'AAPL')

# Шаг 5: Оценка
evaluation_results = step5_evaluate_models(arima_results, cnn_lstm_results, data, 'AAPL')
```

## 📊 Результаты

После выполнения пайплайна в папке `results/` будут созданы:

### Графики:
- `{ticker}_arima_predictions.png` - Прогнозы ARIMA
- `{ticker}_cnn_lstm_predictions.png` - Прогнозы CNN+LSTM
- `{ticker}_model_comparison.png` - Сравнение моделей
- `{ticker}_residuals_comparison.png` - Анализ остатков
- `{ticker}_metrics_comparison.png` - Сравнение метрик
- `{ticker}_training_history.png` - История обучения нейросети

### Таблицы:
- `{ticker}_model_comparison.csv` - Сравнение метрик моделей
- `summary_all_tickers.csv` - Общие результаты по всем тикерам (если запускали --all)

### Пример результатов:

| Model     | MAE    | RMSE   | MAPE (%) | R²     |
|-----------|--------|--------|----------|--------|
| ARIMA     | 0.0245 | 0.0312 | 12.34    | 0.6521 |
| CNN+LSTM  | 0.0183 | 0.0241 | 9.17     | 0.7845 |

## 🔧 Компоненты проекта

### 1. Сбор данных (`data_collection.py`)

- Загрузка исторических цен через `yfinance`
- Вычисление доходностей и волатильности
- Расчет технических индикаторов (SMA, RSI, MACD, Bollinger Bands)
- Сбор новостей через NewsAPI

### 2. Анализ тональности (`sentiment_analysis.py`)

**Два метода:**

- **VADER** (быстрый, словарный подход)
- **FinBERT** (более точный, на основе BERT)

Агрегация тональности по дням:
- `sentiment_mean` - средняя тональность
- `sentiment_std` - разброс тональности
- `news_count` - количество новостей

### 3. Предобработка (`preprocessing.py`)

- Создание временных окон (sequences) для нейросети
- Нормализация данных (StandardScaler)
- Разделение на train/test (80/20)
- Удаление выбросов

### 4. Модель ARIMA (`arima_model.py`)

- Проверка стационарности (ADF test)
- Автоподбор параметров (p, d, q) по AIC
- Обучение и прогнозирование
- Анализ остатков

### 5. Модель CNN+LSTM (`cnn_lstm_model.py`)

**Архитектура:**

```
Input → Conv1D (64) → BatchNorm → MaxPooling → Dropout
      → Conv1D (128) → BatchNorm → MaxPooling → Dropout
      → LSTM (100) → Dropout
      → LSTM (50) → Dropout
      → Dense (50) → Dropout
      → Dense (1) → Output
```

**Callbacks:**
- EarlyStopping (patience=20)
- ModelCheckpoint (сохранение лучшей модели)
- ReduceLROnPlateau (адаптивное изменение learning rate)

### 6. Оценка (`evaluation.py`)

**Метрики:**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- R² (Coefficient of Determination)

**Визуализация:**
- Графики прогнозов vs фактических значений
- Распределение остатков
- Сравнение моделей
- Bar charts метрик

## 🎓 Использование для курсовой работы

### Шаг 1: Запустите пайплайн

```bash
# Для одного тикера (например, Apple)
python main.py --ticker AAPL

# Или для нескольких
python main.py --all
```

### Шаг 2: Соберите результаты

После выполнения у вас будут:

1. **Данные**: Временные ряды с признаками и целевой переменной
2. **Модели**: Обученные ARIMA и CNN+LSTM
3. **Метрики**: Таблицы сравнения качества
4. **Графики**: Визуализации для отчета

### Шаг 3: Напишите курсовую

Используйте файл `Курсовая_CNN_LSTM_Волатильность.md` как шаблон и заполните:

- **Введение**: Обоснование актуальности (готово)
- **Глава 1**: Теоретическая часть (готово)
- **Глава 2**: Описание методов (готово)
- **Глава 3**: 
  - Вставьте скриншоты архитектуры из кода
  - Добавьте таблицы метрик из `results/`
  - Вставьте графики из `results/`
  - Опишите ваши результаты
- **Заключение**: Выводы на основе реальных результатов

### Шаг 4: Экспериментируйте

Попробуйте разные варианты:

```python
# В config.py измените:

# Другой набор признаков
FEATURES = ['Close', 'Volume', 'Returns', 'Volatility', 'sentiment_mean']

# Другие параметры нейросети
CNN_FILTERS = [32, 64, 128]  # Больше слоев
LSTM_UNITS = [150, 100, 50]  # Больше юнитов
SEQUENCE_LENGTH = 90  # Более длинное окно

# Другие компании
TICKERS = ['TSLA', 'NVDA', 'AMD']  # Технологические компании
```

## 📝 Примечания

### О NewsAPI

- **Бесплатный тариф**: 100 запросов/день, данные за последний месяц
- **Для исторических данных**: Нужен платный тариф или альтернативные источники
- **Без API ключа**: Программа работает без новостей (только ценовые данные)

### О вычислительных ресурсах

- **CPU**: Достаточно для небольших экспериментов
- **GPU**: Рекомендуется для ускорения обучения CNN+LSTM
- **RAM**: Минимум 8 ГБ

### Время выполнения (примерно)

- Сбор данных о ценах: 1-2 мин/тикер
- Сбор новостей: 5-10 мин/тикер (зависит от API)
- Анализ тональности (VADER): 1-2 мин
- Анализ тональности (FinBERT): 10-15 мин (первый запуск)
- Обучение ARIMA: 2-5 мин
- Обучение CNN+LSTM: 5-15 мин (CPU), 1-3 мин (GPU)

**Итого**: 20-40 мин на один тикер (полный пайплайн)

## 🐛 Решение проблем

### ModuleNotFoundError

```bash
# Убедитесь, что установлены все зависимости
pip install -r requirements.txt
```

### NLTK data not found

```bash
python -c "import nltk; nltk.download('all')"
```

### TensorFlow GPU не определяется

```bash
# Проверка
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Если пусто - установите CUDA и cuDNN
# Или используйте CPU версию (медленнее, но работает)
```

### NewsAPI ошибки

- Проверьте ключ API в `config.py`
- Проверьте лимиты запросов (100/день на бесплатном тарифе)
- Можно пропустить новости: `python main.py --ticker AAPL` (будут нулевые значения)

## 📚 Дополнительные материалы

- [Yahoo Finance API (yfinance)](https://github.com/ranaroussi/yfinance)
- [NewsAPI Documentation](https://newsapi.org/docs)
- [VADER Sentiment](https://github.com/cjhutto/vaderSentiment)
- [FinBERT](https://huggingface.co/ProsusAI/finbert)
- [ARIMA Tutorial](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html)
- [Keras Documentation](https://keras.io/)

## 📧 Контакты

Если возникли вопросы по проекту - создайте Issue в репозитории или напишите автору.

## 📄 Лицензия

Данный проект создан в образовательных целях для курсовой работы.

---

**Удачи с курсовой работой! 🎓**
