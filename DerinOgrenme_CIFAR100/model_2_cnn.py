"""
AŞAMA 2: 5-Katmanlı Evrişimli Sinir Ağı (Convolutional Neural Network) — Sade
================================================================================
Bu modelde hiçbir iyileştirme tekniği kullanılmamaktadır:
- Dropout: YOK
- Batch Normalization: YOK
- L2 Regularization: YOK
- Data Augmentation: YOK

Amaç: CNN'nin sade haliyle görüntü sınıflandırma performansını ölçmek ve
FCNN ile karşılaştırarak evrişim katmanlarının avantajını göstermek.

Mimari:
  Conv2D(64) → Conv2D(128) → Conv2D(256) → Conv2D(256) → Conv2D(512)
  → GlobalAveragePooling2D → Dense(100)
  
  5 adet Conv2D katmanı = 5 katmanlı CNN
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tensorflow.keras import layers, models
from utils import load_and_preprocess_data, train_and_evaluate, EPOCHS, NUM_CLASSES


def build_model_2():
    """
    5 katmanlı sade CNN modeli oluşturur ve derler.
    
    Evrişim Katmanları (5 adet):
        1. Conv2D(64, 3x3, relu) + MaxPooling2D(2x2)
        2. Conv2D(128, 3x3, relu) + MaxPooling2D(2x2)
        3. Conv2D(256, 3x3, relu) + MaxPooling2D(2x2)
        4. Conv2D(256, 3x3, relu)
        5. Conv2D(512, 3x3, relu)
    
    Sınıflandırma:
        GlobalAveragePooling2D → Dense(100, softmax)
    """
    model = models.Sequential([
        # Giriş katmanı
        layers.Input(shape=(32, 32, 3)),
        
        # Evrişim Katmanı 1
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 2
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 3
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 4
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        
        # Evrişim Katmanı 5
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        
        # Global Average Pooling — Flatten yerine kullanılır
        # Her özellik haritasının ortalamasını alarak boyut küçültür
        layers.GlobalAveragePooling2D(),
        
        # Çıkış katmanı (100 sınıf)
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="Model_2_CNN_Sade")
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    # Veri setini yükle ve ön işle
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess_data()
    
    # Modeli oluştur
    model = build_model_2()
    
    # Eğit ve değerlendir
    history, metrics = train_and_evaluate(
        model, "Model_2_CNN_Sade",
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
