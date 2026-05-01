"""
AŞAMA 6: 5-Katmanlı CNN + Data Augmentation (Veri Çoğaltma)
================================================================================
Bu modelde SADECE Data Augmentation tekniği kullanılmaktadır:
- Data Augmentation: VAR ✓
- Dropout: YOK
- Batch Normalization: YOK
- L2 Regularization: YOK

Amaç: Veri çoğaltmanın overfitting üzerindeki etkisini izole ederek gözlemlemek.

Data Augmentation Nasıl Çalışır?
  Eğitim sırasında her epoch'ta görüntülere rastgele dönüşümler uygulanır:
  - RandomFlip("horizontal"): Yatay çevirme
  - RandomRotation(0.15): ±15% rastgele döndürme (±54°)
  - RandomZoom(0.1): ±10% rastgele yakınlaştırma/uzaklaştırma
  - RandomTranslation(0.1, 0.1): ±10% yatay/dikey kaydırma
  
  Bu sayede model her epoch'ta biraz farklı versiyonlarını görür ve
  veri setinin etkin boyutu artmış gibi davranır. Test sırasında
  augmentation uygulanmaz.

Mimari: Augmentation pipeline + Aşama 2 ile aynı CNN mimarisi.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import tensorflow as tf
from tensorflow.keras import layers, models
from utils import (load_and_preprocess_data, train_and_evaluate, 
                   get_augmentation_layers, EPOCHS, NUM_CLASSES)


def build_model_6():
    """
    5 katmanlı CNN + Data Augmentation modeli oluşturur ve derler.
    
    Augmentation katmanları modelin başına eklenir ve sadece
    training=True modunda (model.fit sırasında) çalışır.
    """
    # Data augmentation pipeline
    data_augmentation = get_augmentation_layers()
    
    model = models.Sequential([
        # Giriş
        layers.Input(shape=(32, 32, 3)),
        
        # Veri çoğaltma katmanları (sadece eğitimde aktif)
        data_augmentation,
        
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
        
        layers.GlobalAveragePooling2D(),
        
        # Çıkış katmanı
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="Model_6_CNN_Augmentation")
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


if __name__ == "__main__":
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess_data()
    model = build_model_6()
    history, metrics = train_and_evaluate(
        model, "Model_6_CNN_Augmentation",
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
