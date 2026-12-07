#!/usr/bin/env python3
"""
GUI Launcher для прогнозирования волатильности
Простой интерфейс с кнопкой запуска
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import subprocess
import threading
import sys
import os

class VolatilityGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Прогнозирование волатильности - CNN+LSTM")
        self.root.geometry("800x600")
        self.root.resizable(True, True)
        
        # Настройка стилей
        style = ttk.Style()
        style.theme_use('aqua' if sys.platform == 'darwin' else 'clam')
        
        self.process = None
        self.setup_ui()
        
    def setup_ui(self):
        # Заголовок
        header = tk.Frame(self.root, bg="#2c3e50", height=80)
        header.pack(fill=tk.X, padx=0, pady=0)
        
        title = tk.Label(
            header, 
            text="🎓 Курсовая работа\nПрогнозирование волатильности фондового рынка",
            font=("Arial", 16, "bold"),
            bg="#2c3e50",
            fg="white",
            pady=15
        )
        title.pack()
        
        # Основной контейнер
        main_frame = tk.Frame(self.root, padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Параметры
        params_frame = tk.LabelFrame(main_frame, text="Параметры запуска", font=("Arial", 12, "bold"), padx=15, pady=15)
        params_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Выбор тикера
        ticker_frame = tk.Frame(params_frame)
        ticker_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(ticker_frame, text="Тикер акции:", font=("Arial", 11)).pack(side=tk.LEFT, padx=(0, 10))
        
        self.ticker_var = tk.StringVar(value="AAPL")
        ticker_combo = ttk.Combobox(
            ticker_frame, 
            textvariable=self.ticker_var,
            values=["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "BAC", "TSLA", "META"],
            width=15,
            font=("Arial", 11)
        )
        ticker_combo.pack(side=tk.LEFT)
        
        # Режим
        mode_frame = tk.Frame(params_frame)
        mode_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(mode_frame, text="Режим:", font=("Arial", 11)).pack(side=tk.LEFT, padx=(0, 10))
        
        self.mode_var = tk.StringVar(value="quick")
        
        tk.Radiobutton(
            mode_frame, 
            text="🚀 Быстрый (без новостей, 20 мин)",
            variable=self.mode_var,
            value="quick",
            font=("Arial", 10)
        ).pack(side=tk.LEFT, padx=(0, 20))
        
        tk.Radiobutton(
            mode_frame, 
            text="📰 Полный (с новостями, 40 мин)",
            variable=self.mode_var,
            value="full",
            font=("Arial", 10)
        ).pack(side=tk.LEFT)
        
        # Кнопки управления
        buttons_frame = tk.Frame(main_frame)
        buttons_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.run_button = tk.Button(
            buttons_frame,
            text="▶️  ЗАПУСТИТЬ АНАЛИЗ",
            command=self.run_analysis,
            font=("Arial", 14, "bold"),
            bg="#27ae60",
            fg="white",
            activebackground="#229954",
            activeforeground="white",
            height=2,
            cursor="hand2",
            relief=tk.RAISED,
            bd=3
        )
        self.run_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        self.stop_button = tk.Button(
            buttons_frame,
            text="⏹ ОСТАНОВИТЬ",
            command=self.stop_analysis,
            font=("Arial", 12, "bold"),
            bg="#e74c3c",
            fg="white",
            activebackground="#c0392b",
            activeforeground="white",
            state=tk.DISABLED,
            cursor="hand2",
            relief=tk.RAISED,
            bd=3
        )
        self.stop_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.results_button = tk.Button(
            buttons_frame,
            text="📊 ОТКРЫТЬ РЕЗУЛЬТАТЫ",
            command=self.open_results,
            font=("Arial", 12, "bold"),
            bg="#3498db",
            fg="white",
            activebackground="#2980b9",
            activeforeground="white",
            cursor="hand2",
            relief=tk.RAISED,
            bd=3
        )
        self.results_button.pack(side=tk.LEFT)
        
        # Прогресс
        progress_frame = tk.Frame(main_frame)
        progress_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.progress = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X)
        
        # Лог вывода
        log_frame = tk.LabelFrame(main_frame, text="Вывод программы", font=("Arial", 11, "bold"), padx=10, pady=10)
        log_frame.pack(fill=tk.BOTH, expand=True)
        
        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            font=("Courier", 10),
            bg="#f8f9fa",
            fg="#2c3e50",
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        # Статус бар
        status_frame = tk.Frame(self.root, bg="#ecf0f1", height=30)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.status_label = tk.Label(
            status_frame,
            text="✅ Готов к запуску",
            font=("Arial", 10),
            bg="#ecf0f1",
            fg="#2c3e50",
            anchor=tk.W,
            padx=10
        )
        self.status_label.pack(fill=tk.X)
        
        # Начальное сообщение
        self.log("=" * 80)
        self.log("🎓 Прогнозирование волатильности фондового рынка")
        self.log("   CNN + LSTM + Анализ новостей")
        self.log("=" * 80)
        self.log("")
        self.log("📋 Инструкция:")
        self.log("   1. Выберите тикер акции (например, AAPL)")
        self.log("   2. Выберите режим (быстрый или полный)")
        self.log("   3. Нажмите 'ЗАПУСТИТЬ АНАЛИЗ'")
        self.log("   4. Дождитесь окончания (~20-40 минут)")
        self.log("   5. Результаты появятся в папке 'results/'")
        self.log("")
        self.log("✅ Готов к работе!")
        self.log("")
        
    def log(self, message):
        """Добавить сообщение в лог"""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
        
    def update_status(self, message, color="#2c3e50"):
        """Обновить статус бар"""
        self.status_label.config(text=message, fg=color)
        
    def run_analysis(self):
        """Запустить анализ"""
        ticker = self.ticker_var.get()
        mode = self.mode_var.get()
        
        if not ticker:
            messagebox.showerror("Ошибка", "Пожалуйста, выберите тикер!")
            return
        
        self.log("=" * 80)
        self.log(f"🚀 ЗАПУСК АНАЛИЗА")
        self.log(f"   Тикер: {ticker}")
        self.log(f"   Режим: {'Быстрый (без новостей)' if mode == 'quick' else 'Полный (с новостями)'}")
        self.log("=" * 80)
        self.log("")
        
        # Отключить кнопку запуска
        self.run_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        
        # Запустить прогресс бар
        self.progress.start(10)
        
        # Обновить статус
        self.update_status("⏳ Выполняется анализ...", "#e67e22")
        
        # Запустить в отдельном потоке
        thread = threading.Thread(target=self._run_analysis_thread, args=(ticker, mode))
        thread.daemon = True
        thread.start()
        
    def _run_analysis_thread(self, ticker, mode):
        """Запустить анализ в отдельном потоке"""
        try:
            # Определить скрипт для запуска
            if mode == "quick":
                script = "quick_demo.py"
            else:
                script = "main.py"
            
            # Получить путь к скрипту
            script_dir = os.path.dirname(os.path.abspath(__file__))
            script_path = os.path.join(script_dir, script)
            
            self.log(f"📂 Рабочая директория: {script_dir}")
            self.log(f"🐍 Запуск скрипта: {script}")
            self.log("")
            
            # Запустить процесс
            cmd = [sys.executable, script_path, "--ticker", ticker]
            
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1,
                cwd=script_dir
            )
            
            # Читать вывод
            for line in self.process.stdout:
                self.log(line.rstrip())
                
            # Дождаться завершения
            self.process.wait()
            
            # Проверить код возврата
            if self.process.returncode == 0:
                self.log("")
                self.log("=" * 80)
                self.log("✅ АНАЛИЗ ЗАВЕРШЕН УСПЕШНО!")
                self.log("=" * 80)
                self.log("")
                self.log("📊 Результаты сохранены в папке 'results/'")
                self.log(f"   - {ticker}_model_comparison.csv - сравнение моделей")
                self.log(f"   - {ticker}_*.png - графики")
                self.log("")
                self.log("💡 Нажмите '📊 ОТКРЫТЬ РЕЗУЛЬТАТЫ' чтобы посмотреть файлы")
                self.log("")
                
                self.update_status("✅ Анализ завершен успешно!", "#27ae60")
                
                # Показать уведомление
                self.root.after(0, lambda: messagebox.showinfo(
                    "Готово!",
                    f"Анализ для {ticker} завершен!\n\nРезультаты сохранены в папке 'results/'"
                ))
            else:
                self.log("")
                self.log("❌ ОШИБКА ПРИ ВЫПОЛНЕНИИ")
                self.log("")
                self.update_status("❌ Ошибка выполнения", "#e74c3c")
                
                self.root.after(0, lambda: messagebox.showerror(
                    "Ошибка",
                    "Произошла ошибка при выполнении.\nПроверьте лог для деталей."
                ))
                
        except Exception as e:
            self.log("")
            self.log(f"❌ ИСКЛЮЧЕНИЕ: {str(e)}")
            self.log("")
            self.update_status("❌ Ошибка", "#e74c3c")
            
            self.root.after(0, lambda: messagebox.showerror(
                "Ошибка",
                f"Произошла ошибка:\n{str(e)}"
            ))
        finally:
            # Вернуть кнопки в исходное состояние
            self.root.after(0, self._reset_buttons)
            
    def stop_analysis(self):
        """Остановить анализ"""
        if self.process and self.process.poll() is None:
            self.log("")
            self.log("⏹ ОСТАНОВКА АНАЛИЗА...")
            self.log("")
            self.process.terminate()
            self.update_status("⏹ Анализ остановлен", "#95a5a6")
            
    def _reset_buttons(self):
        """Вернуть кнопки в исходное состояние"""
        self.run_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.progress.stop()
        
    def open_results(self):
        """Открыть папку с результатами"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(script_dir, "results")
        
        if not os.path.exists(results_dir):
            messagebox.showwarning(
                "Внимание",
                "Папка 'results/' не найдена.\nСначала запустите анализ!"
            )
            return
        
        # Открыть в Finder (macOS) или Explorer (Windows)
        if sys.platform == "darwin":
            subprocess.call(["open", results_dir])
        elif sys.platform == "win32":
            subprocess.call(["explorer", results_dir])
        else:
            subprocess.call(["xdg-open", results_dir])
            
        self.log(f"📂 Открыта папка: {results_dir}")

def main():
    root = tk.Tk()
    app = VolatilityGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
