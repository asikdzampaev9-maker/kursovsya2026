"""
Модуль для оценки и сравнения моделей
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, List
import config


class ModelEvaluator:
    """Класс для оценки качества моделей"""
    
    @staticmethod
    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Вычисление метрик качества
        
        Args:
            y_true: Истинные значения
            y_pred: Предсказанные значения
        
        Returns:
            Словарь с метриками
        """
        
        # Удаление NaN если есть
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        r2 = r2_score(y_true, y_pred)
        
        # Дополнительные метрики
        mse = mean_squared_error(y_true, y_pred)
        max_error = np.max(np.abs(y_true - y_pred))
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MSE': mse,
            'MAPE': mape,
            'R²': r2,
            'Max_Error': max_error
        }
        
        return metrics
    
    @staticmethod
    def print_metrics(metrics: Dict[str, float], model_name: str = "Model"):
        """
        Вывод метрик в консоль
        
        Args:
            metrics: Словарь с метриками
            model_name: Название модели
        """
        
        print(f"\n{'='*50}")
        print(f"📊 Метрики для {model_name}")
        print(f"{'='*50}")
        
        for metric_name, value in metrics.items():
            if metric_name == 'MAPE':
                print(f"  {metric_name:12s}: {value:8.2f}%")
            elif metric_name == 'R²':
                print(f"  {metric_name:12s}: {value:8.4f}")
            else:
                print(f"  {metric_name:12s}: {value:8.6f}")
    
    @staticmethod
    def compare_models(results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Сравнение нескольких моделей
        
        Args:
            results: Словарь {название_модели: {y_true, y_pred}}
        
        Returns:
            DataFrame со сравнением метрик
        """
        
        comparison_data = []
        
        for model_name, data in results.items():
            metrics = ModelEvaluator.compute_metrics(data['y_true'], data['y_pred'])
            metrics['Model'] = model_name
            comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Перестановка колонок
        cols = ['Model'] + [col for col in comparison_df.columns if col != 'Model']
        comparison_df = comparison_df[cols]
        
        return comparison_df
    
    @staticmethod
    def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                        dates: pd.DatetimeIndex = None,
                        title: str = "Predictions vs Actual",
                        save_path: str = None):
        """
        График предсказаний vs фактических значений
        
        Args:
            y_true: Истинные значения
            y_pred: Предсказания
            dates: Даты (опционально)
            title: Заголовок графика
            save_path: Путь для сохранения
        """
        
        fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
        
        if dates is not None:
            ax.plot(dates, y_true, label='Actual', color='black', linewidth=2, alpha=0.7)
            ax.plot(dates, y_pred, label='Predicted', color='red', linewidth=1.5, linestyle='--')
        else:
            ax.plot(y_true, label='Actual', color='black', linewidth=2, alpha=0.7)
            ax.plot(y_pred, label='Predicted', color='red', linewidth=1.5, linestyle='--')
        
        ax.set_xlabel('Time' if dates is not None else 'Sample', fontsize=12)
        ax.set_ylabel('Volatility', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.PLOT_DPI)
            print(f"💾 График сохранен: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_comparison(results: Dict[str, Dict], dates: pd.DatetimeIndex = None,
                       title: str = "Model Comparison",
                       save_path: str = None):
        """
        График сравнения нескольких моделей
        
        Args:
            results: Словарь {название_модели: {y_true, y_pred}}
            dates: Даты
            title: Заголовок
            save_path: Путь для сохранения
        """
        
        fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
        
        # Получаем истинные значения из первой модели
        y_true = list(results.values())[0]['y_true']
        
        if dates is not None:
            ax.plot(dates, y_true, label='Actual', color='black', linewidth=2.5, alpha=0.8)
        else:
            ax.plot(y_true, label='Actual', color='black', linewidth=2.5, alpha=0.8)
        
        # Цвета для разных моделей
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (model_name, data) in enumerate(results.items()):
            y_pred = data['y_pred']
            color = colors[i % len(colors)]
            
            if dates is not None:
                ax.plot(dates, y_pred, label=model_name, color=color, 
                       linewidth=1.5, linestyle='--', alpha=0.7)
            else:
                ax.plot(y_pred, label=model_name, color=color, 
                       linewidth=1.5, linestyle='--', alpha=0.7)
        
        ax.set_xlabel('Time' if dates is not None else 'Sample', fontsize=12)
        ax.set_ylabel('Volatility', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.PLOT_DPI)
            print(f"💾 График сохранен: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                      model_name: str = "Model",
                      save_path: str = None):
        """
        График остатков (residuals)
        
        Args:
            y_true: Истинные значения
            y_pred: Предсказания
            model_name: Название модели
            save_path: Путь для сохранения
        """
        
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Гистограмма остатков
        axes[0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[0].set_title(f'{model_name}: Residuals Distribution', fontweight='bold')
        axes[0].set_xlabel('Residual')
        axes[0].set_ylabel('Frequency')
        axes[0].grid(alpha=0.3)
        
        # Scatter plot остатков
        axes[1].scatter(y_pred, residuals, alpha=0.5)
        axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[1].set_title(f'{model_name}: Residuals vs Predicted', fontweight='bold')
        axes[1].set_xlabel('Predicted Value')
        axes[1].set_ylabel('Residual')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.PLOT_DPI)
            print(f"💾 График сохранен: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_metrics_comparison(comparison_df: pd.DataFrame, save_path: str = None):
        """
        Визуализация сравнения метрик
        
        Args:
            comparison_df: DataFrame со сравнением метрик
            save_path: Путь для сохранения
        """
        
        # Выбираем основные метрики для визуализации
        metrics_to_plot = ['MAE', 'RMSE', 'MAPE', 'R²']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics_to_plot):
            ax = axes[i]
            
            # Определяем, меньше лучше или больше лучше
            if metric == 'R²':
                # Для R² больше значит лучше
                best_idx = comparison_df[metric].idxmax()
                color_map = comparison_df[metric].apply(
                    lambda x: 'green' if x == comparison_df[metric].max() else 'skyblue'
                )
            else:
                # Для остальных метрик меньше значит лучше
                best_idx = comparison_df[metric].idxmin()
                color_map = comparison_df[metric].apply(
                    lambda x: 'green' if x == comparison_df[metric].min() else 'skyblue'
                )
            
            bars = ax.bar(comparison_df['Model'], comparison_df[metric], color=color_map)
            ax.set_title(f'{metric}', fontweight='bold', fontsize=12)
            ax.set_ylabel(metric)
            ax.grid(axis='y', alpha=0.3)
            
            # Добавляем значения на графики
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}' if metric == 'R²' else f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.PLOT_DPI, bbox_inches='tight')
            print(f"💾 График сохранен: {save_path}")
        
        plt.show()


def evaluate_and_compare(arima_results: dict, cnn_lstm_results: dict,
                        preprocessor, test_dates: pd.DatetimeIndex,
                        ticker: str):
    """
    Полная оценка и сравнение моделей
    
    Args:
        arima_results: Результаты ARIMA
        cnn_lstm_results: Результаты CNN+LSTM
        preprocessor: Объект препроцессора для денормализации
        test_dates: Даты тестовой выборки
        ticker: Тикер компании
    """
    
    print("=" * 60)
    print("ОЦЕНКА И СРАВНЕНИЕ МОДЕЛЕЙ")
    print("=" * 60)
    
    evaluator = ModelEvaluator()
    
    # Денормализация предсказаний CNN+LSTM
    cnn_lstm_pred_original = preprocessor.inverse_transform_target(
        cnn_lstm_results['predictions']
    )
    
    # Истинные значения
    y_true_arima = arima_results['y_true']
    y_true_cnn_lstm = cnn_lstm_results['y_true']
    
    # Предсказания
    y_pred_arima = arima_results['predictions']
    y_pred_cnn_lstm = cnn_lstm_pred_original
    
    # Вычисление метрик для ARIMA
    print(f"\n{'='*50}")
    print("📈 ARIMA")
    print(f"{'='*50}")
    metrics_arima = evaluator.compute_metrics(y_true_arima, y_pred_arima)
    evaluator.print_metrics(metrics_arima, "ARIMA")
    
    # Вычисление метрик для CNN+LSTM
    print(f"\n{'='*50}")
    print("📈 CNN+LSTM")
    print(f"{'='*50}")
    metrics_cnn_lstm = evaluator.compute_metrics(y_true_cnn_lstm, y_pred_cnn_lstm)
    evaluator.print_metrics(metrics_cnn_lstm, "CNN+LSTM")
    
    # Сравнительная таблица
    results_dict = {
        'ARIMA': {'y_true': y_true_arima, 'y_pred': y_pred_arima},
        'CNN+LSTM': {'y_true': y_true_cnn_lstm, 'y_pred': y_pred_cnn_lstm}
    }
    
    comparison_df = evaluator.compare_models(results_dict)
    
    print(f"\n{'='*50}")
    print("📊 СРАВНЕНИЕ МОДЕЛЕЙ")
    print(f"{'='*50}")
    print(comparison_df.to_string(index=False))
    
    # Сохранение таблицы
    comparison_df.to_csv(f'{config.RESULTS_PATH}/{ticker}_model_comparison.csv', index=False)
    print(f"\n💾 Таблица сохранена: {ticker}_model_comparison.csv")
    
    # Визуализация
    
    # 1. График предсказаний ARIMA
    evaluator.plot_predictions(
        y_true_arima, y_pred_arima,
        dates=test_dates,
        title=f'{ticker}: ARIMA Predictions vs Actual',
        save_path=f'{config.RESULTS_PATH}/{ticker}_arima_predictions.png'
    )
    
    # 2. График предсказаний CNN+LSTM
    evaluator.plot_predictions(
        y_true_cnn_lstm, y_pred_cnn_lstm,
        dates=test_dates[config.SEQUENCE_LENGTH:],  # С учетом окна
        title=f'{ticker}: CNN+LSTM Predictions vs Actual',
        save_path=f'{config.RESULTS_PATH}/{ticker}_cnn_lstm_predictions.png'
    )
    
    # 3. Сравнение моделей на одном графике
    # Выравниваем длины (CNN+LSTM короче на sequence_length)
    offset = len(y_true_arima) - len(y_true_cnn_lstm)
    results_dict_aligned = {
        'ARIMA': {'y_true': y_true_arima[offset:], 'y_pred': y_pred_arima[offset:]},
        'CNN+LSTM': {'y_true': y_true_cnn_lstm, 'y_pred': y_pred_cnn_lstm}
    }
    
    evaluator.plot_comparison(
        results_dict_aligned,
        dates=test_dates[config.SEQUENCE_LENGTH:],
        title=f'{ticker}: Model Comparison',
        save_path=f'{config.RESULTS_PATH}/{ticker}_model_comparison.png'
    )
    
    # 4. Остатки для обеих моделей
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # ARIMA residuals
    residuals_arima = y_true_arima - y_pred_arima
    axes[0, 0].hist(residuals_arima, bins=30, edgecolor='black', alpha=0.7, color='blue')
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0, 0].set_title('ARIMA: Residuals Distribution', fontweight='bold')
    axes[0, 0].set_xlabel('Residual')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(alpha=0.3)
    
    axes[0, 1].scatter(y_pred_arima, residuals_arima, alpha=0.5, color='blue')
    axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[0, 1].set_title('ARIMA: Residuals vs Predicted', fontweight='bold')
    axes[0, 1].set_xlabel('Predicted Value')
    axes[0, 1].set_ylabel('Residual')
    axes[0, 1].grid(alpha=0.3)
    
    # CNN+LSTM residuals
    residuals_cnn_lstm = y_true_cnn_lstm - y_pred_cnn_lstm
    axes[1, 0].hist(residuals_cnn_lstm, bins=30, edgecolor='black', alpha=0.7, color='red')
    axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[1, 0].set_title('CNN+LSTM: Residuals Distribution', fontweight='bold')
    axes[1, 0].set_xlabel('Residual')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(alpha=0.3)
    
    axes[1, 1].scatter(y_pred_cnn_lstm, residuals_cnn_lstm, alpha=0.5, color='red')
    axes[1, 1].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[1, 1].set_title('CNN+LSTM: Residuals vs Predicted', fontweight='bold')
    axes[1, 1].set_xlabel('Predicted Value')
    axes[1, 1].set_ylabel('Residual')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{config.RESULTS_PATH}/{ticker}_residuals_comparison.png', dpi=config.PLOT_DPI)
    print(f"💾 График остатков сохранен")
    plt.show()
    
    # 5. Сравнение метрик
    evaluator.plot_metrics_comparison(
        comparison_df,
        save_path=f'{config.RESULTS_PATH}/{ticker}_metrics_comparison.png'
    )
    
    print(f"\n✅ Оценка и сравнение завершены!")
    
    return {
        'comparison_df': comparison_df,
        'metrics_arima': metrics_arima,
        'metrics_cnn_lstm': metrics_cnn_lstm
    }


def main():
    """Тестирование оценки"""
    
    # Генерация тестовых данных
    np.random.seed(42)
    n = 100
    
    y_true = np.random.randn(n) * 0.1 + 0.5
    y_pred_arima = y_true + np.random.randn(n) * 0.05
    y_pred_cnn_lstm = y_true + np.random.randn(n) * 0.03
    
    evaluator = ModelEvaluator()
    
    # Вычисление метрик
    metrics_arima = evaluator.compute_metrics(y_true, y_pred_arima)
    metrics_cnn_lstm = evaluator.compute_metrics(y_true, y_pred_cnn_lstm)
    
    evaluator.print_metrics(metrics_arima, "ARIMA")
    evaluator.print_metrics(metrics_cnn_lstm, "CNN+LSTM")
    
    # Сравнение
    results = {
        'ARIMA': {'y_true': y_true, 'y_pred': y_pred_arima},
        'CNN+LSTM': {'y_true': y_true, 'y_pred': y_pred_cnn_lstm}
    }
    
    comparison_df = evaluator.compare_models(results)
    print(f"\n{comparison_df}")


if __name__ == "__main__":
    main()
