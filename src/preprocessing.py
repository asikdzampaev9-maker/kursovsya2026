"""
Модуль предобработки данных для моделирования
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, List
import pickle
import config


class DataPreprocessor:
    """Класс для предобработки данных перед моделированием"""
    
    def __init__(self):
        self.scaler_X = None
        self.scaler_y = None
    
    def create_target(self, df: pd.DataFrame, target_col: str = 'Volatility', 
                      horizon: int = 1) -> pd.DataFrame:
        """
        Создание целевой переменной (волатильность на следующий период)
        
        Args:
            df: DataFrame с данными
            target_col: Название колонки с волатильностью
            horizon: Горизонт прогнозирования (дней вперед)
        
        Returns:
            DataFrame с добавленной целевой переменной
        """
        df[config.TARGET] = df[target_col].shift(-horizon)
        return df
    
    def select_features(self, df: pd.DataFrame, features: List[str] = None) -> pd.DataFrame:
        """Выбор признаков для моделирования"""
        
        if features is None:
            features = config.FEATURES
        
        # Проверка наличия признаков
        available_features = [f for f in features if f in df.columns]
        missing_features = set(features) - set(available_features)
        
        if missing_features:
            print(f"⚠️ Отсутствующие признаки: {missing_features}")
        
        # Добавляем целевую переменную
        if config.TARGET in df.columns:
            available_features.append(config.TARGET)
        
        return df[available_features]
    
    def remove_outliers(self, df: pd.DataFrame, columns: List[str], 
                        threshold: float = 5.0) -> pd.DataFrame:
        """
        Удаление выбросов на основе z-score
        
        Args:
            df: DataFrame
            columns: Колонки для проверки на выбросы
            threshold: Порог z-score (обычно 3-5)
        """
        df_clean = df.copy()
        
        for col in columns:
            if col in df.columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > threshold
                print(f"  {col}: удалено {outliers.sum()} выбросов")
                df_clean = df_clean[~outliers]
        
        return df_clean
    
    def split_train_test(self, df: pd.DataFrame, 
                         train_ratio: float = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Разделение на обучающую и тестовую выборки
        
        Args:
            df: DataFrame с данными
            train_ratio: Доля обучающей выборки
        
        Returns:
            (train_df, test_df)
        """
        if train_ratio is None:
            train_ratio = config.TRAIN_TEST_SPLIT
        
        train_size = int(len(df) * train_ratio)
        
        train_df = df.iloc[:train_size]
        test_df = df.iloc[train_size:]
        
        print(f"📊 Разделение данных:")
        print(f"  Обучающая выборка: {len(train_df)} записей ({train_ratio*100:.0f}%)")
        print(f"  Тестовая выборка: {len(test_df)} записей ({(1-train_ratio)*100:.0f}%)")
        
        return train_df, test_df
    
    def create_sequences(self, data: np.ndarray, target: np.ndarray, 
                         sequence_length: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Создание временных последовательностей для нейронных сетей
        
        Args:
            data: Массив с признаками
            target: Массив с целевой переменной
            sequence_length: Длина последовательности
        
        Returns:
            (X, y) - массивы последовательностей
        """
        if sequence_length is None:
            sequence_length = config.SEQUENCE_LENGTH
        
        X, y = [], []
        
        for i in range(len(data) - sequence_length):
            X.append(data[i:i + sequence_length])
            y.append(target[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def normalize_data(self, train_data: np.ndarray, test_data: np.ndarray = None,
                       method: str = 'standard') -> Tuple[np.ndarray, np.ndarray]:
        """
        Нормализация данных
        
        Args:
            train_data: Обучающие данные
            test_data: Тестовые данные (опционально)
            method: 'standard' (StandardScaler) или 'minmax' (MinMaxScaler)
        
        Returns:
            (normalized_train, normalized_test) или только normalized_train
        """
        
        if method == 'standard':
            self.scaler_X = StandardScaler()
        elif method == 'minmax':
            self.scaler_X = MinMaxScaler()
        else:
            raise ValueError("method должен быть 'standard' или 'minmax'")
        
        # Для 3D массивов (sequences)
        if train_data.ndim == 3:
            original_shape = train_data.shape
            train_data_reshaped = train_data.reshape(-1, train_data.shape[-1])
            train_normalized = self.scaler_X.fit_transform(train_data_reshaped)
            train_normalized = train_normalized.reshape(original_shape)
            
            if test_data is not None:
                test_original_shape = test_data.shape
                test_data_reshaped = test_data.reshape(-1, test_data.shape[-1])
                test_normalized = self.scaler_X.transform(test_data_reshaped)
                test_normalized = test_normalized.reshape(test_original_shape)
                return train_normalized, test_normalized
            
            return train_normalized, None
        
        # Для 2D массивов
        train_normalized = self.scaler_X.fit_transform(train_data)
        
        if test_data is not None:
            test_normalized = self.scaler_X.transform(test_data)
            return train_normalized, test_normalized
        
        return train_normalized, None
    
    def normalize_target(self, train_target: np.ndarray, 
                         test_target: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """Нормализация целевой переменной"""
        
        self.scaler_y = StandardScaler()
        
        train_normalized = self.scaler_y.fit_transform(train_target.reshape(-1, 1))
        
        if test_target is not None:
            test_normalized = self.scaler_y.transform(test_target.reshape(-1, 1))
            return train_normalized, test_normalized
        
        return train_normalized, None
    
    def inverse_transform_target(self, predictions: np.ndarray) -> np.ndarray:
        """Обратное преобразование прогнозов"""
        
        if self.scaler_y is None:
            return predictions
        
        return self.scaler_y.inverse_transform(predictions.reshape(-1, 1)).flatten()
    
    def save_scalers(self, path: str = 'data/models'):
        """Сохранение скейлеров"""
        
        if self.scaler_X is not None:
            with open(f'{path}/scaler_X.pkl', 'wb') as f:
                pickle.dump(self.scaler_X, f)
        
        if self.scaler_y is not None:
            with open(f'{path}/scaler_y.pkl', 'wb') as f:
                pickle.dump(self.scaler_y, f)
        
        print(f"💾 Скейлеры сохранены в {path}")
    
    def load_scalers(self, path: str = 'data/models'):
        """Загрузка скейлеров"""
        
        try:
            with open(f'{path}/scaler_X.pkl', 'rb') as f:
                self.scaler_X = pickle.load(f)
            
            with open(f'{path}/scaler_y.pkl', 'rb') as f:
                self.scaler_y = pickle.load(f)
            
            print(f"✅ Скейлеры загружены из {path}")
        except FileNotFoundError:
            print(f"⚠️ Скейлеры не найдены в {path}")


def prepare_data_for_modeling(ticker: str, features: List[str] = None,
                               sequence_length: int = None) -> dict:
    """
    Полная подготовка данных для моделирования
    
    Args:
        ticker: Тикер компании
        features: Список признаков
        sequence_length: Длина последовательности
    
    Returns:
        Словарь с подготовленными данными
    """
    
    print("=" * 60)
    print(f"ПОДГОТОВКА ДАННЫХ ДЛЯ МОДЕЛИРОВАНИЯ: {ticker}")
    print("=" * 60)
    
    # Загрузка объединенных данных
    data_file = f'{config.DATA_PROCESSED_PATH}/{ticker}_combined.csv'
    df = pd.read_csv(data_file, parse_dates=['Date'], index_col='Date')
    
    print(f"📊 Загружено {len(df)} записей")
    
    # Инициализация препроцессора
    preprocessor = DataPreprocessor()
    
    # Создание целевой переменной
    df = preprocessor.create_target(df)
    
    # Выбор признаков
    df = preprocessor.select_features(df, features)
    
    # Удаление NaN
    df.dropna(inplace=True)
    print(f"📊 После удаления NaN: {len(df)} записей")
    
    # Разделение на train/test
    train_df, test_df = preprocessor.split_train_test(df)
    
    # Подготовка для нейросетей (с последовательностями)
    if sequence_length is None:
        sequence_length = config.SEQUENCE_LENGTH
    
    feature_cols = [col for col in df.columns if col != config.TARGET]
    
    # Train data
    X_train_values = train_df[feature_cols].values
    y_train_values = train_df[config.TARGET].values
    
    X_train_seq, y_train_seq = preprocessor.create_sequences(
        X_train_values, y_train_values, sequence_length
    )
    
    # Test data
    X_test_values = test_df[feature_cols].values
    y_test_values = test_df[config.TARGET].values
    
    X_test_seq, y_test_seq = preprocessor.create_sequences(
        X_test_values, y_test_values, sequence_length
    )
    
    print(f"\n📦 Последовательности созданы:")
    print(f"  X_train shape: {X_train_seq.shape}")
    print(f"  y_train shape: {y_train_seq.shape}")
    print(f"  X_test shape: {X_test_seq.shape}")
    print(f"  y_test shape: {y_test_seq.shape}")
    
    # Нормализация
    print(f"\n🔧 Нормализация данных...")
    X_train_norm, X_test_norm = preprocessor.normalize_data(X_train_seq, X_test_seq, method='standard')
    y_train_norm, y_test_norm = preprocessor.normalize_target(y_train_seq, y_test_seq)
    
    # Сохранение скейлеров
    preprocessor.save_scalers()
    
    # Подготовка для ARIMA (без последовательностей, только целевая переменная)
    arima_train = train_df[config.TARGET].values
    arima_test = test_df[config.TARGET].values
    
    result = {
        'preprocessor': preprocessor,
        'train_df': train_df,
        'test_df': test_df,
        'X_train': X_train_norm,
        'y_train': y_train_norm.flatten(),
        'X_test': X_test_norm,
        'y_test': y_test_norm.flatten(),
        'y_test_original': y_test_seq,  # Ненормализованные для метрик
        'arima_train': arima_train,
        'arima_test': arima_test,
        'feature_names': feature_cols,
        'sequence_length': sequence_length
    }
    
    print(f"\n✅ Данные подготовлены для моделирования!")
    
    return result


def main():
    """Тестирование препроцессинга"""
    
    ticker = 'AAPL'
    data = prepare_data_for_modeling(ticker)
    
    print(f"\n📊 Итоговая статистика:")
    print(f"  Количество признаков: {len(data['feature_names'])}")
    print(f"  Признаки: {data['feature_names']}")
    print(f"  Длина последовательности: {data['sequence_length']}")


if __name__ == "__main__":
    main()
