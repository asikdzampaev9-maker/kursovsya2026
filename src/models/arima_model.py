"""
Модель ARIMA для прогнозирования волатильности
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import itertools
import warnings
warnings.filterwarnings('ignore')

import config


class ARIMAModel:
    """Класс для работы с моделью ARIMA"""
    
    def __init__(self):
        self.model = None
        self.fitted_model = None
        self.best_order = None
    
    def check_stationarity(self, series: np.ndarray, alpha: float = 0.05) -> bool:
        """
        Проверка стационарности ряда с помощью расширенного теста Дики-Фуллера
        
        Args:
            series: Временной ряд
            alpha: Уровень значимости
        
        Returns:
            True если ряд стационарен, иначе False
        """
        result = adfuller(series, autolag='AIC')
        
        print(f"\n📊 Augmented Dickey-Fuller Test:")
        print(f"  ADF Statistic: {result[0]:.6f}")
        print(f"  p-value: {result[1]:.6f}")
        print(f"  Critical Values:")
        for key, value in result[4].items():
            print(f"    {key}: {value:.3f}")
        
        is_stationary = result[1] < alpha
        
        if is_stationary:
            print(f"  ✅ Ряд СТАЦИОНАРЕН (p-value < {alpha})")
        else:
            print(f"  ⚠️ Ряд НЕСТАЦИОНАРЕН (p-value >= {alpha})")
        
        return is_stationary
    
    def find_best_params(self, train_data: np.ndarray, 
                         max_p: int = None, max_d: int = None, 
                         max_q: int = None) -> tuple:
        """
        Поиск оптимальных параметров ARIMA по критерию AIC
        
        Args:
            train_data: Обучающие данные
            max_p, max_d, max_q: Максимальные значения параметров
        
        Returns:
            (p, d, q) - лучшие параметры
        """
        
        if max_p is None:
            max_p = config.ARIMA_MAX_P
        if max_d is None:
            max_d = config.ARIMA_MAX_D
        if max_q is None:
            max_q = config.ARIMA_MAX_Q
        
        print(f"\n🔍 Поиск оптимальных параметров ARIMA...")
        print(f"  Диапазон: p=[0,{max_p}], d=[0,{max_d}], q=[0,{max_q}]")
        
        # Генерация всех комбинаций
        p = range(0, max_p + 1)
        d = range(0, max_d + 1)
        q = range(0, max_q + 1)
        pdq = list(itertools.product(p, d, q))
        
        best_aic = np.inf
        best_params = None
        results_list = []
        
        for params in pdq:
            try:
                model = ARIMA(train_data, order=params)
                fitted = model.fit()
                
                results_list.append({
                    'order': params,
                    'aic': fitted.aic,
                    'bic': fitted.bic
                })
                
                if fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_params = params
                    
            except Exception as e:
                continue
        
        # Вывод топ-5 моделей
        results_df = pd.DataFrame(results_list).sort_values('aic').head(5)
        print(f"\n📈 Топ-5 моделей по AIC:")
        print(results_df.to_string(index=False))
        
        self.best_order = best_params
        print(f"\n✅ Лучшие параметры: ARIMA{best_params}, AIC={best_aic:.2f}")
        
        return best_params
    
    def fit(self, train_data: np.ndarray, order: tuple = None):
        """
        Обучение модели ARIMA
        
        Args:
            train_data: Обучающие данные
            order: Параметры (p, d, q). Если None, будет проведен автоподбор
        """
        
        # Автоподбор параметров если не заданы
        if order is None:
            order = self.find_best_params(train_data)
        
        self.best_order = order
        
        print(f"\n🔧 Обучение ARIMA{order}...")
        
        self.model = ARIMA(train_data, order=order)
        self.fitted_model = self.model.fit()
        
        print(f"✅ Модель обучена")
        print(f"\n{self.fitted_model.summary()}")
    
    def forecast(self, steps: int) -> np.ndarray:
        """
        Прогнозирование
        
        Args:
            steps: Количество шагов вперед
        
        Returns:
            Массив прогнозов
        """
        
        if self.fitted_model is None:
            raise ValueError("Модель не обучена. Вызовите fit() сначала.")
        
        forecast = self.fitted_model.forecast(steps=steps)
        
        return forecast.values
    
    def get_residuals(self) -> np.ndarray:
        """Получение остатков модели"""
        
        if self.fitted_model is None:
            raise ValueError("Модель не обучена")
        
        return self.fitted_model.resid
    
    def save_model(self, path: str):
        """Сохранение модели"""
        
        if self.fitted_model is None:
            raise ValueError("Модель не обучена")
        
        self.fitted_model.save(path)
        print(f"💾 Модель сохранена: {path}")
    
    def load_model(self, path: str):
        """Загрузка модели"""
        
        from statsmodels.tsa.arima.model import ARIMAResults
        self.fitted_model = ARIMAResults.load(path)
        print(f"✅ Модель загружена: {path}")


def train_arima_model(train_data: np.ndarray, test_data: np.ndarray, 
                      ticker: str, order: tuple = None) -> dict:
    """
    Полный цикл обучения и прогнозирования ARIMA
    
    Args:
        train_data: Обучающие данные
        test_data: Тестовые данные
        ticker: Тикер компании
        order: Параметры ARIMA (если None - автоподбор)
    
    Returns:
        Словарь с результатами
    """
    
    print("=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛИ ARIMA")
    print("=" * 60)
    
    # Инициализация модели
    arima = ARIMAModel()
    
    # Проверка стационарности
    arima.check_stationarity(train_data)
    
    # Обучение
    arima.fit(train_data, order=order)
    
    # Прогнозирование
    print(f"\n🔮 Прогнозирование на {len(test_data)} шагов...")
    predictions = arima.forecast(steps=len(test_data))
    
    # Сохранение модели
    model_path = f'{config.MODELS_PATH}/{ticker}_arima.pkl'
    arima.save_model(model_path)
    
    # Возврат результатов
    result = {
        'model': arima,
        'predictions': predictions,
        'order': arima.best_order,
        'residuals': arima.get_residuals()
    }
    
    print(f"\n✅ ARIMA обучение завершено")
    
    return result


def main():
    """Тестирование модели ARIMA"""
    
    # Генерация тестовых данных (случайное блуждание с волатильностью)
    np.random.seed(42)
    n = 1000
    returns = np.random.normal(0, 0.02, n)
    prices = 100 * np.exp(np.cumsum(returns))
    volatility = pd.Series(returns).rolling(20).std() * np.sqrt(252)
    volatility = volatility.dropna().values
    
    # Разделение
    train_size = int(len(volatility) * 0.8)
    train = volatility[:train_size]
    test = volatility[train_size:]
    
    # Обучение
    result = train_arima_model(train, test, 'TEST')
    
    print(f"\n📊 Первые 5 прогнозов: {result['predictions'][:5]}")


if __name__ == "__main__":
    main()
