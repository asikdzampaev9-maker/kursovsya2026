"""
Скрипт для создания .exe файла для Windows
Использует PyInstaller для упаковки GUI приложения
"""

import PyInstaller.__main__
import os
import sys

# Путь к директории проекта
project_dir = os.path.dirname(os.path.abspath(__file__))

# Параметры для PyInstaller
PyInstaller.__main__.run([
    'gui_launcher.py',
    '--name=VolatilityForecasting',
    '--onefile',
    '--windowed',
    '--icon=icon.ico' if os.path.exists('icon.ico') else '',
    f'--add-data={os.path.join(project_dir, "src")}{os.pathsep}src',
    f'--add-data={os.path.join(project_dir, "config.py")}{os.pathsep}.',
    f'--add-data={os.path.join(project_dir, "requirements.txt")}{os.pathsep}.',
    '--hidden-import=tensorflow',
    '--hidden-import=keras',
    '--hidden-import=sklearn',
    '--hidden-import=statsmodels',
    '--hidden-import=yfinance',
    '--hidden-import=transformers',
    '--hidden-import=nltk',
    '--collect-all=tensorflow',
    '--collect-all=keras',
    '--noconsole',
])
