#!/bin/bash

# Скрипт быстрой установки и запуска проекта
# Использование: ./setup_and_run.sh [ticker]

set -e  # Остановка при ошибке

echo "╔════════════════════════════════════════════════════════════╗"
echo "║                                                            ║"
echo "║   Прогнозирование волатильности фондового рынка           ║"
echo "║   CNN+LSTM + Анализ новостей                              ║"
echo "║                                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Определение тикера (по умолчанию AAPL)
TICKER=${1:-AAPL}

echo "🎯 Тикер: $TICKER"
echo ""

# Проверка Python
echo "📋 Проверка Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 не установлен!"
    echo "   Установите Python 3.9+: https://www.python.org/downloads/"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✅ Python версия: $PYTHON_VERSION"
echo ""

# Создание виртуального окружения
if [ ! -d "venv" ]; then
    echo "📦 Создание виртуального окружения..."
    python3 -m venv venv
    echo "✅ Виртуальное окружение создано"
else
    echo "✅ Виртуальное окружение уже существует"
fi
echo ""

# Активация виртуального окружения
echo "🔌 Активация виртуального окружения..."
source venv/bin/activate
echo "✅ Окружение активировано"
echo ""

# Установка зависимостей
echo "📥 Установка зависимостей..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
echo "   Установка библиотек (это может занять несколько минут)..."
pip install -r requirements.txt > /dev/null 2>&1

if [ $? -eq 0 ]; then
    echo "✅ Все зависимости установлены"
else
    echo "⚠️ Некоторые зависимости не установились"
    echo "   Попробуйте вручную: pip install -r requirements.txt"
fi
echo ""

# Загрузка NLTK данных
echo "📚 Загрузка данных NLTK..."
python3 -c "import nltk; nltk.download('stopwords', quiet=True); nltk.download('punkt', quiet=True)" > /dev/null 2>&1
echo "✅ NLTK данные загружены"
echo ""

# Создание структуры папок
echo "📁 Создание структуры папок..."
mkdir -p data/{raw,processed,models}
mkdir -p results
mkdir -p notebooks
echo "✅ Структура создана"
echo ""

# Выбор режима запуска
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Выберите режим:                                           ║"
echo "║                                                            ║"
echo "║  [1] Быстрая демонстрация (без новостей, ~20 мин)        ║"
echo "║  [2] Полный пайплайн (требуется NewsAPI, ~40 мин)        ║"
echo "║  [3] Только установка (не запускать)                      ║"
echo "║                                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

read -p "Выбор [1/2/3]: " MODE

case $MODE in
    1)
        echo ""
        echo "🚀 Запуск быстрой демонстрации..."
        echo "   Тикер: $TICKER"
        echo "   Это займет около 20-30 минут"
        echo ""
        python3 quick_demo.py --ticker $TICKER
        ;;
    2)
        echo ""
        echo "⚙️ Проверка API ключа..."
        
        # Проверка наличия API ключа в config.py
        if grep -q "NEWS_API_KEY = 'YOUR_API_KEY_HERE'" config.py; then
            echo "⚠️ API ключ не настроен!"
            echo ""
            echo "Чтобы использовать полный пайплайн с новостями:"
            echo "1. Получите бесплатный ключ: https://newsapi.org/"
            echo "2. Откройте config.py"
            echo "3. Замените 'YOUR_API_KEY_HERE' на ваш ключ"
            echo ""
            read -p "Запустить без новостей? [y/n]: " CONTINUE
            
            if [[ $CONTINUE == "y" || $CONTINUE == "Y" ]]; then
                echo ""
                echo "🚀 Запуск без новостей..."
                python3 main.py --ticker $TICKER --no-collect
            else
                echo "Настройте API ключ и запустите снова"
                exit 0
            fi
        else
            echo "✅ API ключ найден"
            echo ""
            echo "🚀 Запуск полного пайплайна..."
            echo "   Это займет около 40 минут"
            echo ""
            python3 main.py --ticker $TICKER
        fi
        ;;
    3)
        echo ""
        echo "✅ Установка завершена!"
        echo ""
        echo "Для запуска используйте:"
        echo "  source venv/bin/activate"
        echo "  python quick_demo.py --ticker $TICKER"
        exit 0
        ;;
    *)
        echo "❌ Неверный выбор"
        exit 1
        ;;
esac

# Проверка результатов
if [ $? -eq 0 ]; then
    echo ""
    echo "╔════════════════════════════════════════════════════════════╗"
    echo "║                                                            ║"
    echo "║  ✅ ГОТОВО!                                               ║"
    echo "║                                                            ║"
    echo "╚════════════════════════════════════════════════════════════╝"
    echo ""
    echo "📂 Результаты сохранены в:"
    echo "   • Графики: results/"
    echo "   • Модели: data/models/"
    echo "   • Данные: data/processed/"
    echo ""
    echo "📊 Основные файлы:"
    ls -lh results/*.png 2>/dev/null | awk '{print "   •", $9}' || echo "   (графики будут созданы после запуска)"
    echo ""
    echo "📖 Следующие шаги:"
    echo "   1. Откройте results/ и посмотрите графики"
    echo "   2. Изучите results/${TICKER}_model_comparison.csv"
    echo "   3. Используйте материалы для курсовой работы"
    echo "   4. Читайте INSTRUCTIONS.md для подробностей"
    echo ""
    echo "💡 Совет: Для интерактивной работы откройте:"
    echo "   jupyter notebook notebooks/experiment.ipynb"
    echo ""
else
    echo ""
    echo "❌ Произошла ошибка при выполнении"
    echo "   Проверьте вывод выше для деталей"
    exit 1
fi
