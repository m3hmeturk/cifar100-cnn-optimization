"""
AŞAMA 5: 5-Katmanlı CNN + Batch Normalization (Toplu Normalizasyon)
================================================================================
Bu modelde SADECE Batch Normalization tekniği kullanılmaktadır:
- Batch Normalization: VAR ✓
- Dropout: YOK
- L2 Regularization: YOK
- Data Augmentation: YOK

Amaç: Batch Normalization'ın eğitim hızı ve model performansı üzerindeki
etkisini izole ederek gözlemlemek.

Batch Normalization Nasıl Çalışır?
  Her mini-batch'te, katman çıkışlarını normalize eder:
    x̂ = (x - μ_batch) / √(σ²_batch + ε)
    y = γ * x̂ + β
  
  Burada γ (scale) ve β (shift) öğrenilebilir parametrelerdir.
  
  Faydaları:
  - Internal Covariate Shift problemini azaltır
  - Daha yüksek learning rate kullanılabilir
  - Eğitim hızlanır
  - Hafif bir regularization etkisi vardır

Mimari: Aşama 2 ile aynı CNN mimarisi + her Conv2D sonrasında BatchNorm.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tensorflow.keras import layers, models
from utils import load_and_preprocess_data, train_and_evaluate, EPOCHS, NUM_CLASSES


def build_model_5():
    """
    5 katmanlı CNN + Batch Normalization modeli oluşturur ve derler.
    
    Not: BatchNormalization, Conv2D'den sonra, activation'dan ÖNCE uygulanır.
    Bu nedenle Conv2D'de activation kullanılmaz, BN sonrası ayrıca ReLU eklenir.
    (Bu, akademik best practice'tir: Conv → BN → ReLU)
    """
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        
        # Evrişim Katmanı 1 + BatchNorm
        layers.Conv2D(64, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 2 + BatchNorm
        layers.Conv2D(128, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 3 + BatchNorm
        layers.Conv2D(256, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 4 + BatchNorm
        layers.Conv2D(256, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        
        # Evrişim Katmanı 5 + BatchNorm
        layers.Conv2D(512, (3, 3), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        
        layers.GlobalAveragePooling2D(),
        
        # Çıkış katmanı
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="Model_5_CNN_BatchNorm")
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess_data()
    model = build_model_5()
    history, metrics = train_and_evaluate(
        model, "Model_5_CNN_BatchNorm",
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
