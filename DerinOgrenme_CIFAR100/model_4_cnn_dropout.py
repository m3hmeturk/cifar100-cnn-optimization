"""
AŞAMA 4: 5-Katmanlı CNN + Dropout (Nöron Kapatma)
================================================================================
Bu modelde SADECE Dropout tekniği kullanılmaktadır:
- Dropout: VAR ✓
- Batch Normalization: YOK
- L2 Regularization: YOK
- Data Augmentation: YOK

Amaç: Dropout'un overfitting üzerindeki etkisini izole ederek gözlemlemek.

Dropout Nasıl Çalışır?
  Eğitim sırasında her iterasyonda belirli bir oranda nöronun çıkışı rastgele
  sıfırlanır. Bu, ağın belirli nöronlara aşırı bağımlılığını azaltır ve
  "co-adaptation" (birlikte adaptasyon) problemini çözer. Test sırasında
  tüm nöronlar aktiftir, çıkışlar dropout oranıyla ölçeklenir.

Dropout Oranları:
  - Conv blokları arasında: 0.25 (%25 nöron kapatılır)
  - Dense katmandan sonra: 0.50 (%50 nöron kapatılır)

Mimari: Aşama 2 ile aynı CNN mimarisi + stratejik Dropout katmanları.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tensorflow.keras import layers, models
from utils import load_and_preprocess_data, train_and_evaluate, EPOCHS, NUM_CLASSES


def build_model_4():
    """
    5 katmanlı CNN + Dropout modeli oluşturur ve derler.
    """
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        
        # Evrişim Katmanı 1
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),  # Evrişim bloğu sonrası %25 dropout
        
        # Evrişim Katmanı 2
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Evrişim Katmanı 3
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Evrişim Katmanı 4
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Dropout(0.25),
        
        # Evrişim Katmanı 5
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Dropout(0.25),
        
        layers.GlobalAveragePooling2D(),
        
        # Dense katman + yüksek oranlı Dropout
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),  # Karar katmanında %50 dropout
        
        # Çıkış katmanı
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="Model_4_CNN_Dropout")
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess_data()
    model = build_model_4()
    history, metrics = train_and_evaluate(
        model, "Model_4_CNN_Dropout",
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
