"""
AŞAMA 3: 5-Katmanlı CNN + L2 Regularization (Düzenlileştirme)
================================================================================
Bu modelde SADECE L2 Regularization tekniği kullanılmaktadır:
- Dropout: YOK
- Batch Normalization: YOK
- Data Augmentation: YOK
- L2 Regularization: VAR ✓

Amaç: L2 düzenlileştirmenin overfitting (aşırı öğrenme) üzerindeki etkisini
izole ederek gözlemlemek.

L2 Regularization Nasıl Çalışır?
  Kayıp fonksiyonuna λ * Σ(w²) terimi eklenir. Bu, büyük ağırlıkları cezalandırır
  ve modelin daha basit (düşük kapasiteli) bir çözüm öğrenmesine zorlar.
  Böylece overfitting azalır.

Mimari: Aşama 2 ile aynı CNN mimarisi + tüm katmanlara L2 eklendi.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tensorflow.keras import layers, models, regularizers
from utils import load_and_preprocess_data, train_and_evaluate, EPOCHS, NUM_CLASSES


def build_model_3():
    """
    5 katmanlı CNN + L2 Regularization modeli oluşturur ve derler.
    
    L2 ceza katsayısı (λ): 0.0005
    L2 her Conv2D katmanının kernel_regularizer parametresine eklenir.
    """
    # L2 regularization katsayısı
    l2_lambda = 0.0005
    l2_reg = regularizers.l2(l2_lambda)
    
    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        
        # Evrişim Katmanı 1 + L2
        layers.Conv2D(64, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=l2_reg),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 2 + L2
        layers.Conv2D(128, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=l2_reg),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 3 + L2
        layers.Conv2D(256, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=l2_reg),
        layers.MaxPooling2D((2, 2)),
        
        # Evrişim Katmanı 4 + L2
        layers.Conv2D(256, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=l2_reg),
        
        # Evrişim Katmanı 5 + L2
        layers.Conv2D(512, (3, 3), padding='same', activation='relu',
                      kernel_regularizer=l2_reg),
        
        layers.GlobalAveragePooling2D(),
        
        # Çıkış katmanı
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="Model_3_CNN_L2_Regularization")
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess_data()
    model = build_model_3()
    history, metrics = train_and_evaluate(
        model, "Model_3_CNN_L2_Regularization",
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
