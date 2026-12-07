#!/bin/bash
# Скрипт для создания .app для macOS

echo "========================================"
echo "  Создание .app для macOS"
echo "========================================"
echo ""

# Проверка Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 не установлен!"
    exit 1
fi

echo "✅ Python3 найден: $(python3 --version)"
echo ""

# Установка py2app
echo "[1/4] Установка py2app..."
pip3 install py2app

echo ""
echo "[2/4] Установка зависимостей проекта..."
pip3 install -r requirements.txt

echo ""
echo "[3/4] Создание setup.py для py2app..."

cat > setup_app.py << 'EOF'
from setuptools import setup

APP = ['gui_launcher.py']
DATA_FILES = [
    ('', ['config.py', 'requirements.txt']),
    ('src', ['src/__init__.py', 'src/data_collection.py', 'src/sentiment_analysis.py', 
             'src/preprocessing.py', 'src/evaluation.py']),
    ('src/models', ['src/models/arima_model.py', 'src/models/cnn_lstm_model.py']),
]
OPTIONS = {
    'argv_emulation': True,
    'iconfile': 'icon.icns' if os.path.exists('icon.icns') else None,
    'plist': {
        'CFBundleName': 'Volatility Forecasting',
        'CFBundleDisplayName': 'Прогнозирование волатильности',
        'CFBundleGetInfoString': 'CNN+LSTM для прогнозирования волатильности',
        'CFBundleIdentifier': 'com.coursework.volatility',
        'CFBundleVersion': '1.0.0',
        'CFBundleShortVersionString': '1.0.0',
        'NSHumanReadableCopyright': 'Copyright © 2026 А.Д. Джампаев'
    },
    'packages': ['tensorflow', 'keras', 'sklearn', 'statsmodels', 'yfinance', 
                 'transformers', 'nltk', 'numpy', 'pandas', 'matplotlib'],
    'includes': ['tkinter'],
}

import os
setup(
    app=APP,
    data_files=DATA_FILES,
    options={'py2app': OPTIONS},
    setup_requires=['py2app'],
)
EOF

echo ""
echo "[4/4] Создание .app файла..."
python3 setup_app.py py2app

echo ""
if [ -d "dist/gui_launcher.app" ]; then
    echo "========================================"
    echo "  ✅ ГОТОВО!"
    echo "========================================"
    echo ""
    echo "📦 .app файл создан: dist/gui_launcher.app"
    echo ""
    echo "Запустите его двойным кликом!"
    echo ""
    
    # Открыть папку
    open dist
else
    echo "❌ Не удалось создать .app файл"
    echo "Проверьте ошибки выше"
fi
