@echo off
REM Скрипт для создания EXE файла на Windows

echo ========================================
echo   Создание EXE для Windows
echo ========================================
echo.

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не установлен!
    echo Скачайте Python с https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/4] Установка PyInstaller...
pip install pyinstaller

echo.
echo [2/4] Установка зависимостей проекта...
pip install -r requirements.txt

echo.
echo [3/4] Создание EXE файла...
python build_exe.py

echo.
echo [4/4] Проверка результата...
if exist "dist\VolatilityForecasting.exe" (
    echo.
    echo ========================================
    echo   ГОТОВО!
    echo ========================================
    echo.
    echo EXE файл создан: dist\VolatilityForecasting.exe
    echo.
    echo Запустите его двойным кликом!
    echo.
    
    REM Открыть папку с EXE
    explorer dist
) else (
    echo.
    echo [ОШИБКА] Не удалось создать EXE файл
    echo Проверьте ошибки выше
)

echo.
pause
