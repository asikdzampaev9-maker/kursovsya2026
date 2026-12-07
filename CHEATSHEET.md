# 📋 Шпаргалка по командам

## 🚀 Быстрый старт

### Вариант 1: Автоматическая установка и запуск
```bash
cd volatility_forecasting
./setup_and_run.sh AAPL
```

### Вариант 2: Ручная установка
```bash
# 1. Создание окружения
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# или: venv\Scripts\activate  # Windows

# 2. Установка зависимостей
pip install -r requirements.txt

# 3. NLTK данные
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# 4. Запуск
python quick_demo.py --ticker AAPL
```

---

## 🎯 Основные команды

### Быстрая демонстрация (без новостей)
```bash
python quick_demo.py --ticker AAPL
```

### Полный пайплайн (один тикер)
```bash
python main.py --ticker AAPL
```

### Несколько тикеров
```bash
python main.py --all
```

### Использовать существующие данные
```bash
python main.py --ticker AAPL --no-collect
```

---

## 📓 Jupyter Notebook

```bash
# Запуск Jupyter
jupyter notebook

# Откройте: notebooks/experiment.ipynb
```

---

## 📊 Просмотр результатов

### Таблица метрик
```bash
cat results/AAPL_model_comparison.csv
# или
open results/AAPL_model_comparison.csv  # macOS
```

### Графики
```bash
open results/AAPL_*.png  # macOS
# или откройте папку results/ в проводнике
```

### История обучения
```bash
cat data/models/AAPL_training_history.csv
```

---

## 🔧 Настройка параметров

### Изменить тикеры
Отредактируйте `config.py`:
```python
TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'TSLA']
```

### Изменить период данных
```python
START_DATE = '2020-01-01'
END_DATE = '2024-12-31'
```

### Настроить CNN+LSTM
```python
CNN_FILTERS = [64, 128, 256]  # Больше слоев
LSTM_UNITS = [150, 100, 50]   # Больше юнитов
EPOCHS = 150                   # Больше эпох
```

### Добавить API ключ
```python
NEWS_API_KEY = 'ваш_ключ_здесь'
```

---

## 🐍 Python API

### Импорт модулей
```python
from src.data_collection import PriceDataCollector
from src.sentiment_analysis import SentimentAnalyzer
from src.preprocessing import prepare_data_for_modeling
from src.models.arima_model import train_arima_model
from src.models.cnn_lstm_model import train_cnn_lstm_model
from src.evaluation import evaluate_and_compare
```

### Пример использования
```python
# Сбор данных
collector = PriceDataCollector(['AAPL'], '2020-01-01', '2024-12-31')
df = collector.process_ticker('AAPL')

# Подготовка
data = prepare_data_for_modeling('AAPL')

# Обучение
arima_results = train_arima_model(
    data['arima_train'], 
    data['arima_test'], 
    'AAPL'
)

cnn_lstm_results = train_cnn_lstm_model(
    data['X_train'], data['y_train'],
    data['X_test'], data['y_test'],
    'AAPL'
)
```

---

## 📁 Структура файлов

```
volatility_forecasting/
├── main.py                   # Главный файл
├── quick_demo.py            # Быстрая демонстрация
├── config.py                # Конфигурация
├── src/                     # Исходный код
│   ├── data_collection.py
│   ├── sentiment_analysis.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   └── models/
│       ├── arima_model.py
│       └── cnn_lstm_model.py
├── data/                    # Данные
│   ├── raw/                # Сырые данные
│   ├── processed/          # Обработанные
│   └── models/             # Модели
└── results/                # Результаты
```

---

## 🔍 Проверка установки

### Python версия
```bash
python3 --version
# Должна быть 3.9+
```

### Проверка библиотек
```bash
python3 -c "import tensorflow; print(tensorflow.__version__)"
python3 -c "import pandas; print(pandas.__version__)"
python3 -c "import yfinance; print(yfinance.__version__)"
```

### GPU доступен?
```bash
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

---

## 🐛 Решение проблем

### ModuleNotFoundError
```bash
pip install -r requirements.txt
```

### NLTK data not found
```bash
python -c "import nltk; nltk.download('all')"
```

### TensorFlow warnings
```bash
# Игнорировать warnings
export TF_CPP_MIN_LOG_LEVEL=2
```

### Нет памяти для обучения
Уменьшите в `config.py`:
```python
BATCH_SIZE = 16  # было 32
SEQUENCE_LENGTH = 30  # было 60
```

---

## 💾 Экспорт результатов

### Копировать все результаты
```bash
# В новую папку
cp -r results/ ~/Desktop/курсовая_результаты/

# Или в архив
tar -czf results.tar.gz results/
```

### Только графики
```bash
cp results/*.png ~/Desktop/графики/
```

### Только таблицы
```bash
cp results/*.csv ~/Desktop/таблицы/
```

---

## 📄 Конвертация Markdown в Word

### С помощью Pandoc
```bash
# Установка Pandoc
brew install pandoc  # macOS
# или apt-get install pandoc  # Linux

# Конвертация
pandoc Курсовая_CNN_LSTM_Волатильность.md -o Курсовая.docx
```

### Online конвертеры
- https://markdowntoword.com/
- https://word2md.com/ (обратно)

---

## 🧪 Тестирование

### Тест отдельных модулей
```bash
# Сбор данных
python src/data_collection.py

# Sentiment analysis
python src/sentiment_analysis.py

# Preprocessing
python src/preprocessing.py

# ARIMA модель
python src/models/arima_model.py

# CNN+LSTM модель
python src/models/cnn_lstm_model.py

# Evaluation
python src/evaluation.py
```

---

## 📊 Просмотр данных

### Pandas в терминале
```bash
python3 << EOF
import pandas as pd
df = pd.read_csv('results/AAPL_model_comparison.csv')
print(df)
EOF
```

### CSV в таблицу
```bash
column -t -s, results/AAPL_model_comparison.csv
```

---

## 🔄 Обновление проекта

### Обновить зависимости
```bash
pip install --upgrade -r requirements.txt
```

### Очистить данные
```bash
rm -rf data/raw/*
rm -rf data/processed/*
rm -rf data/models/*
rm -rf results/*
```

### Переустановить окружение
```bash
rm -rf venv/
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 📚 Полезные ссылки

- **Документация проекта:** README.md
- **Инструкции для курсовой:** INSTRUCTIONS.md
- **Описание проекта:** PROJECT_SUMMARY.md
- **Шаблон курсовой:** Курсовая_CNN_LSTM_Волатильность.md

---

## ⚡ Частые сценарии

### 1. Быстро протестировать на одной компании
```bash
python quick_demo.py --ticker AAPL
```

### 2. Обработать несколько компаний
```bash
# В config.py:
TICKERS = ['AAPL', 'MSFT', 'GOOGL']

# Запуск:
python main.py --all
```

### 3. Эксперименты с параметрами
```bash
# 1. Измените config.py
# 2. Запустите с existing data:
python main.py --ticker AAPL --no-collect
```

### 4. Использование в Jupyter
```bash
jupyter notebook
# Откройте notebooks/experiment.ipynb
# Запустите ячейки
```

### 5. Получить только метрики (без обучения)
```python
from src.evaluation import ModelEvaluator
import numpy as np

y_true = np.array([...])
y_pred = np.array([...])

metrics = ModelEvaluator.compute_metrics(y_true, y_pred)
print(metrics)
```

---

## 🎓 Для защиты курсовой

### Запустить демо перед комиссией
```bash
# Терминал 1: Запуск
python quick_demo.py --ticker TSLA

# Терминал 2: Мониторинг
watch -n 1 'ls -lh results/'
```

### Показать структуру
```bash
tree -L 2  # если установлен tree
# или
find . -type d -maxdepth 2
```

### Показать код архитектуры
```bash
grep -A 50 "def build_model" src/models/cnn_lstm_model.py
```

---

**Шпаргалка готова! 🎉**

Сохраните этот файл для быстрого доступа к командам.
