"""
AŞAMA 1: 5-Katmanlı Tam Bağlantılı Sinir Ağı (Fully Connected Neural Network)
================================================================================
Bu modelde hiçbir iyileştirme tekniği kullanılmamaktadır:
- Dropout: YOK
- Batch Normalization: YOK
- L2 Regularization: YOK
- Data Augmentation: YOK

Amaç: FCNN'nin görüntü verileri üzerindeki temel performansını ölçmek ve
CNN ile karşılaştırmak için bir baseline (referans) oluşturmaktır.

Mimari:
  Input (32x32x3=3072) → Dense(512) → Dense(256) → Dense(128) → Dense(64) → Dense(100)
  Toplam 5 Dense katman (Flatten giriş dönüşümüdür, katman sayılmaz)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tensorflow.keras import layers, models
from utils import load_and_preprocess_data, train_and_evaluate, EPOCHS, NUM_CLASSES


def build_model_1():
    """
    5 katmanlı FCNN modeli oluşturur ve derler.
    
    Katmanlar:
        1. Dense(512, relu) — Birinci gizli katman
        2. Dense(256, relu) — İkinci gizli katman
        3. Dense(128, relu) — Üçüncü gizli katman
        4. Dense(64, relu)  — Dördüncü gizli katman
        5. Dense(100, softmax) — Çıkış katmanı (100 sınıf)
    """
    model = models.Sequential([
        # Giriş dönüşümü: 32x32x3 = 3072 boyutlu vektöre çevir
        layers.Flatten(input_shape=(32, 32, 3)),
        
        # Katman 1: Birinci gizli katman
        layers.Dense(512, activation='relu'),
        
        # Katman 2: İkinci gizli katman
        layers.Dense(256, activation='relu'),
        
        # Katman 3: Üçüncü gizli katman
        layers.Dense(128, activation='relu'),
        
        # Katman 4: Dördüncü gizli katman
        layers.Dense(64, activation='relu'),
        
        # Katman 5: Çıkış katmanı (100 sınıf için softmax)
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="Model_1_FCNN_Sade")
    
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
    model = build_model_1()
    
    # Eğit ve değerlendir
    history, metrics = train_and_evaluate(
        model, "Model_1_FCNN_Sade",
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
