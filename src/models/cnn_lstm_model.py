"""
Гибридная модель CNN+LSTM для прогнозирования волатильности
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, LSTM, Dense, Dropout, 
    BatchNormalization, Input, Flatten
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

import config


class CNNLSTMModel:
    """Гибридная модель CNN+LSTM"""
    
    def __init__(self, sequence_length: int, n_features: int):
        """
        Инициализация модели
        
        Args:
            sequence_length: Длина входной последовательности
            n_features: Количество признаков
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.history = None
    
    def build_model(self, cnn_filters: list = None, cnn_kernel_size: int = None,
                    lstm_units: list = None, dense_units: int = None,
                    dropout_rate: float = None) -> Model:
        """
        Построение архитектуры CNN+LSTM
        
        Args:
            cnn_filters: Список количества фильтров для CNN слоев
            cnn_kernel_size: Размер ядра свертки
            lstm_units: Список количества юнитов для LSTM слоев
            dense_units: Количество юнитов в Dense слое
            dropout_rate: Коэффициент Dropout
        
        Returns:
            Keras модель
        """
        
        # Значения по умолчанию из config
        if cnn_filters is None:
            cnn_filters = config.CNN_FILTERS
        if cnn_kernel_size is None:
            cnn_kernel_size = config.CNN_KERNEL_SIZE
        if lstm_units is None:
            lstm_units = config.LSTM_UNITS
        if dense_units is None:
            dense_units = config.DENSE_UNITS
        if dropout_rate is None:
            dropout_rate = config.DROPOUT_RATE
        
        print(f"🏗️ Построение модели CNN+LSTM")
        print(f"  Вход: ({self.sequence_length}, {self.n_features})")
        print(f"  CNN фильтры: {cnn_filters}")
        print(f"  LSTM юниты: {lstm_units}")
        
        model = Sequential([
            # Входной слой
            Input(shape=(self.sequence_length, self.n_features)),
            
            # CNN Block 1
            Conv1D(filters=cnn_filters[0], kernel_size=cnn_kernel_size, 
                   activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate * 0.5),
            
            # CNN Block 2
            Conv1D(filters=cnn_filters[1], kernel_size=cnn_kernel_size, 
                   activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate * 0.5),
            
            # LSTM Block 1
            LSTM(lstm_units[0], return_sequences=True),
            Dropout(dropout_rate),
            
            # LSTM Block 2
            LSTM(lstm_units[1], return_sequences=False),
            Dropout(dropout_rate),
            
            # Dense layers
            Dense(dense_units, activation='relu'),
            Dropout(dropout_rate * 0.7),
            
            # Output layer
            Dense(1)  # Прогноз волатильности
        ])
        
        # Компиляция
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        
        print(f"\n📋 Архитектура модели:")
        model.summary()
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = None, batch_size: int = None,
              patience: int = None, model_path: str = None) -> dict:
        """
        Обучение модели
        
        Args:
            X_train: Обучающие данные (признаки)
            y_train: Обучающие данные (целевая переменная)
            X_val: Валидационные данные (признаки)
            y_val: Валидационные данные (целевая переменная)
            epochs: Количество эпох
            batch_size: Размер батча
            patience: Patience для EarlyStopping
            model_path: Путь для сохранения лучшей модели
        
        Returns:
            История обучения
        """
        
        if self.model is None:
            raise ValueError("Модель не построена. Вызовите build_model() сначала.")
        
        # Значения по умолчанию
        if epochs is None:
            epochs = config.EPOCHS
        if batch_size is None:
            batch_size = config.BATCH_SIZE
        if patience is None:
            patience = config.EARLY_STOPPING_PATIENCE
        if model_path is None:
            model_path = f'{config.MODELS_PATH}/cnn_lstm_best.h5'
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Валидационные данные
        if X_val is None or y_val is None:
            validation_split = 0.2
            validation_data = None
        else:
            validation_split = 0.0
            validation_data = (X_val, y_val)
        
        print(f"\n🎯 Обучение модели...")
        print(f"  Эпохи: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Early stopping patience: {patience}")
        
        # Обучение
        history = self.model.fit(
            X_train, y_train,
            validation_split=validation_split,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history.history
        
        print(f"\n✅ Обучение завершено")
        print(f"  Лучшая val_loss: {min(self.history['val_loss']):.6f}")
        print(f"  Лучшая val_mae: {min(self.history['val_mae']):.6f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Прогнозирование
        
        Args:
            X: Входные данные
        
        Returns:
            Предсказания
        """
        
        if self.model is None:
            raise ValueError("Модель не построена или не обучена")
        
        predictions = self.model.predict(X, verbose=0)
        
        return predictions.flatten()
    
    def plot_training_history(self, save_path: str = None):
        """
        Визуализация истории обучения
        
        Args:
            save_path: Путь для сохранения графика
        """
        
        if self.history is None:
            raise ValueError("Модель еще не обучена")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(self.history['loss'], label='Train Loss')
        axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # MAE
        axes[1].plot(self.history['mae'], label='Train MAE')
        axes[1].plot(self.history['val_mae'], label='Val MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=config.PLOT_DPI)
            print(f"💾 График сохранен: {save_path}")
        
        plt.show()
    
    def save_model(self, path: str):
        """Сохранение модели"""
        
        if self.model is None:
            raise ValueError("Модель не построена")
        
        self.model.save(path)
        print(f"💾 Модель сохранена: {path}")
    
    def load_model(self, path: str):
        """Загрузка модели"""
        
        self.model = keras.models.load_model(path)
        print(f"✅ Модель загружена: {path}")


def train_cnn_lstm_model(X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         ticker: str) -> dict:
    """
    Полный цикл обучения CNN+LSTM
    
    Args:
        X_train: Обучающие признаки
        y_train: Обучающая целевая переменная
        X_test: Тестовые признаки
        y_test: Тестовая целевая переменная
        ticker: Тикер компании
    
    Returns:
        Словарь с результатами
    """
    
    print("=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛИ CNN+LSTM")
    print("=" * 60)
    
    # Параметры
    sequence_length = X_train.shape[1]
    n_features = X_train.shape[2]
    
    # Инициализация модели
    cnn_lstm = CNNLSTMModel(sequence_length, n_features)
    
    # Построение архитектуры
    cnn_lstm.build_model()
    
    # Обучение
    model_path = f'{config.MODELS_PATH}/{ticker}_cnn_lstm_best.h5'
    history = cnn_lstm.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        model_path=model_path
    )
    
    # Визуализация обучения
    plot_path = f'{config.RESULTS_PATH}/{ticker}_training_history.png'
    cnn_lstm.plot_training_history(save_path=plot_path)
    
    # Прогнозирование
    print(f"\n🔮 Прогнозирование на тестовой выборке...")
    predictions = cnn_lstm.predict(X_test)
    
    # Сохранение истории обучения
    history_df = pd.DataFrame(history)
    history_df.to_csv(f'{config.MODELS_PATH}/{ticker}_training_history.csv', index=False)
    
    # Финальное сохранение модели
    final_model_path = f'{config.MODELS_PATH}/{ticker}_cnn_lstm_final.h5'
    cnn_lstm.save_model(final_model_path)
    
    result = {
        'model': cnn_lstm,
        'predictions': predictions,
        'history': history
    }
    
    print(f"\n✅ CNN+LSTM обучение завершено")
    
    return result


def main():
    """Тестирование модели CNN+LSTM"""
    
    # Генерация тестовых данных
    np.random.seed(42)
    
    sequence_length = 60
    n_features = 10
    n_samples = 1000
    
    X = np.random.randn(n_samples, sequence_length, n_features)
    y = np.random.randn(n_samples)
    
    # Разделение
    train_size = int(n_samples * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Обучение
    result = train_cnn_lstm_model(X_train, y_train, X_test, y_test, 'TEST')
    
    print(f"\n📊 Первые 5 прогнозов: {result['predictions'][:5]}")


if __name__ == "__main__":
    main()
