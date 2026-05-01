"""
Yardımcı Fonksiyonlar — Derin Öğrenme Modelleri Performans Karşılaştırması
CIFAR-100 Veri Seti üzerinde 6 farklı model mimarisinin eğitimi ve değerlendirilmesi.

Bu modül, veri yükleme, ön işleme, grafik çizimi ve metrik hesaplama
fonksiyonlarını içerir.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUI olmadan grafik kaydetmek için
import json
import os
import tensorflow as tf
from tensorflow.keras.datasets import cifar100
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# ========================= SABİTLER =========================
IMG_HEIGHT = 32
IMG_WIDTH = 32
NUM_CLASSES = 100
BATCH_SIZE = 128
EPOCHS = 50
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Tekrarlanabilirlik için rastgelelik tohumları
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)


# ========================= VERİ YÜKLEME =========================
def load_and_preprocess_data():
    """
    CIFAR-100 veri setini yükler ve ön işleme adımlarını uygular.
    
    İşleme adımları:
    1. Veri setini yükleme (Keras built-in)
    2. Piksel değerlerini [0, 1] aralığına normalizasyon
    3. Etiketleri one-hot encoding'e dönüştürme
    4. Train setini train (%80) ve validation (%20) olarak ayırma
    
    Returns:
        x_train, y_train: Eğitim verileri (40.000 görsel)
        x_val, y_val: Doğrulama verileri (10.000 görsel)
        x_test, y_test: Test verileri (10.000 görsel)
    """
    print("=" * 60)
    print("CIFAR-100 VERI SETI YUKLENIYOR...")
    print("=" * 60)
    
    # CIFAR-100 veri setini indir/yükle
    (x_train_full, y_train_full), (x_test, y_test) = cifar100.load_data()
    
    print(f"\n[HAM VERI BILGILERI]")
    print(f"  Egitim seti boyutu  : {x_train_full.shape}")
    print(f"  Test seti boyutu    : {x_test.shape}")
    print(f"  Piksel araligi      : [{x_train_full.min()}, {x_train_full.max()}]")
    print(f"  Etiket araligi      : [{y_train_full.min()}, {y_train_full.max()}]")
    print(f"  Sinif sayisi        : {NUM_CLASSES}")
    print(f"  Goruntu boyutu      : {IMG_HEIGHT}x{IMG_WIDTH}x3")
    
    # 1. Piksel normalizasyonu: [0, 255] → [0.0, 1.0]
    x_train_full = x_train_full.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # 2. Etiketleri one-hot encoding'e dönüştür
    y_train_full = tf.keras.utils.to_categorical(y_train_full, NUM_CLASSES)
    y_test = tf.keras.utils.to_categorical(y_test, NUM_CLASSES)
    
    # 3. Train setini train ve validation olarak böl
    # 50.000 → 40.000 train + 10.000 validation
    split_idx = 40000
    x_train = x_train_full[:split_idx]
    y_train = y_train_full[:split_idx]
    x_val = x_train_full[split_idx:]
    y_val = y_train_full[split_idx:]
    
    print(f"\n[ON ISLEME SONRASI]")
    print(f"  Egitim seti     : {x_train.shape[0]:,} gorsel")
    print(f"  Dogrulama seti  : {x_val.shape[0]:,} gorsel")
    print(f"  Test seti       : {x_test.shape[0]:,} gorsel")
    print(f"  Piksel araligi  : [{x_train.min():.1f}, {x_train.max():.1f}]")
    print(f"  Etiket sekli    : {y_train.shape} (one-hot encoded)")
    print("=" * 60)
    
    return x_train, y_train, x_val, y_val, x_test, y_test


def create_tf_datasets(x_train, y_train, x_val, y_val, x_test, y_test):
    """
    NumPy dizilerini tf.data.Dataset pipeline'ına dönüştürür.
    Cache, shuffle ve prefetch ile performans optimizasyonu uygular.
    """
    AUTOTUNE = tf.data.AUTOTUNE
    
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(10000, seed=SEED).batch(BATCH_SIZE).prefetch(AUTOTUNE)
    
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_ds = test_ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    
    return train_ds, val_ds, test_ds


# ========================= GRAFİK FONKSİYONLARI =========================
def plot_training_history(history, model_name, save_dir=RESULTS_DIR):
    """
    Eğitim geçmişinden accuracy ve loss grafiklerini çizer ve kaydeder.
    
    Args:
        history: model.fit() çıktısı (History objesi veya dict)
        model_name: Model ismi (dosya adı ve başlık için)
        save_dir: Grafiklerin kaydedileceği klasör
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # History objesi veya dict'ten verileri al
    if hasattr(history, 'history'):
        hist = history.history
    else:
        hist = history
    
    epochs_range = range(1, len(hist['accuracy']) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{model_name} — Eğitim Sonuçları', fontsize=14, fontweight='bold')
    
    # Accuracy grafiği
    axes[0].plot(epochs_range, hist['accuracy'], 'b-', label='Eğitim Doğruluğu', linewidth=2)
    axes[0].plot(epochs_range, hist['val_accuracy'], 'r-', label='Doğrulama Doğruluğu', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Doğruluk (Accuracy)', fontsize=11)
    axes[0].set_title('Doğruluk Grafiği', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Loss grafiği
    axes[1].plot(epochs_range, hist['loss'], 'b-', label='Eğitim Kaybı', linewidth=2)
    axes[1].plot(epochs_range, hist['val_loss'], 'r-', label='Doğrulama Kaybı', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Kayıp (Loss)', fontsize=11)
    axes[1].set_title('Kayıp Grafiği', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(save_dir, f"{model_name}_training.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Egitim grafigi kaydedildi: {filepath}")


def plot_confusion_matrix(y_true, y_pred, model_name, save_dir=RESULTS_DIR, top_n=20):
    """
    Confusion matrix'i çizer ve kaydeder.
    100 sınıf olduğu için en çok hata yapılan top_n sınıfı gösterir.
    
    Args:
        y_true: Gerçek etiketler (one-hot veya int)
        y_pred: Tahmin edilen etiketler (olasılık veya int)
        model_name: Model ismi
        save_dir: Kayıt klasörü
        top_n: Gösterilecek sınıf sayısı
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # One-hot'tan int'e dönüştür
    if len(y_true.shape) > 1:
        y_true_int = np.argmax(y_true, axis=1)
    else:
        y_true_int = y_true
    
    if len(y_pred.shape) > 1:
        y_pred_int = np.argmax(y_pred, axis=1)
    else:
        y_pred_int = y_pred
    
    # Tam confusion matrix
    cm = confusion_matrix(y_true_int, y_pred_int)
    
    # En çok hata yapılan sınıfları bul
    errors_per_class = np.sum(cm, axis=1) - np.diag(cm)
    top_error_classes = np.argsort(errors_per_class)[-top_n:]
    
    # Alt matrix oluştur
    cm_sub = cm[np.ix_(top_error_classes, top_error_classes)]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_sub, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=top_error_classes, yticklabels=top_error_classes)
    ax.set_xlabel('Tahmin Edilen Sınıf', fontsize=12)
    ax.set_ylabel('Gerçek Sınıf', fontsize=12)
    ax.set_title(f'{model_name} — Confusion Matrix (En Çok Hata Yapılan {top_n} Sınıf)', fontsize=13)
    
    plt.tight_layout()
    filepath = os.path.join(save_dir, f"{model_name}_confusion_matrix.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Confusion matrix kaydedildi: {filepath}")


# ========================= DEĞERLENDİRME =========================
def evaluate_model(model, x_test, y_test, model_name, save_dir=RESULTS_DIR):
    """
    Modeli test seti üzerinde değerlendirir ve tüm metrikleri hesaplar/kaydeder.
    
    Returns:
        dict: Test metrikleri (accuracy, loss, precision, recall, f1 vb.)
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"{model_name} - TEST SETI DEGERLENDIRMESI")
    print(f"{'='*60}")
    
    # Test loss ve accuracy
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"  Test Kaybi (Loss)     : {test_loss:.4f}")
    print(f"  Test Dogrulugu (Acc)  : {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    # Tahminler
    y_pred = model.predict(x_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Classification report
    report = classification_report(y_true_classes, y_pred_classes, 
                                   output_dict=True, zero_division=0)
    
    print(f"  Macro Precision       : {report['macro avg']['precision']:.4f}")
    print(f"  Macro Recall          : {report['macro avg']['recall']:.4f}")
    print(f"  Macro F1-Score        : {report['macro avg']['f1-score']:.4f}")
    print(f"  Weighted F1-Score     : {report['weighted avg']['f1-score']:.4f}")
    
    # Confusion matrix çiz
    plot_confusion_matrix(y_test, y_pred, model_name, save_dir)
    
    # Classification report'u kaydet
    report_text = classification_report(y_true_classes, y_pred_classes, zero_division=0)
    report_path = os.path.join(save_dir, f"{model_name}_classification_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"{model_name} — Classification Report\n")
        f.write("=" * 60 + "\n")
        f.write(f"Test Accuracy: {test_accuracy:.4f}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n\n")
        f.write(report_text)
    print(f"  [OK] Classification report kaydedildi: {report_path}")
    
    # Metrik sözlüğü oluştur
    metrics = {
        'model_name': model_name,
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy),
        'macro_precision': float(report['macro avg']['precision']),
        'macro_recall': float(report['macro avg']['recall']),
        'macro_f1': float(report['macro avg']['f1-score']),
        'weighted_f1': float(report['weighted avg']['f1-score']),
        'total_params': int(model.count_params())
    }
    
    return metrics


def save_history(history, model_name, save_dir=RESULTS_DIR):
    """
    Eğitim geçmişini JSON olarak kaydeder (sonradan karşılaştırma için).
    """
    os.makedirs(save_dir, exist_ok=True)
    
    if hasattr(history, 'history'):
        hist = history.history
    else:
        hist = history
    
    # NumPy float'ları Python float'a çevir
    hist_serializable = {}
    for key, values in hist.items():
        hist_serializable[key] = [float(v) for v in values]
    
    filepath = os.path.join(save_dir, f"{model_name}_history.json")
    with open(filepath, 'w') as f:
        json.dump(hist_serializable, f, indent=2)
    print(f"  [OK] Egitim gecmisi kaydedildi: {filepath}")
    
    return hist_serializable


def save_metrics(metrics, model_name, save_dir=RESULTS_DIR):
    """
    Model metriklerini JSON olarak kaydeder.
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"{model_name}_metrics.json")
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  [OK] Metrikler kaydedildi: {filepath}")


def train_and_evaluate(model, model_name, x_train, y_train, x_val, y_val, 
                       x_test, y_test, epochs=EPOCHS):
    """
    Bir modeli eğitir, değerlendirir ve tüm çıktıları kaydeder.
    Bu fonksiyon her model dosyasından çağrılır.
    
    Args:
        model: Derlenmiş Keras modeli
        model_name: Model ismi
        x_train, y_train: Eğitim verileri
        x_val, y_val: Doğrulama verileri
        x_test, y_test: Test verileri
        epochs: Eğitim epoch sayısı
    
    Returns:
        history: Eğitim geçmişi
        metrics: Test metrikleri
    """
    print(f"\n{'#'*60}")
    print(f"  {model_name} - EGITIM BASLIYOR")
    print(f"  Epoch: {epochs} | Batch Size: {BATCH_SIZE}")
    print(f"{'#'*60}\n")
    
    # Model özetini yazdır
    model.summary()
    
    # Model özetini dosyaya kaydet
    summary_path = os.path.join(RESULTS_DIR, f"{model_name}_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    
    # Eğitim
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    
    # Grafikleri çiz ve kaydet
    plot_training_history(history, model_name)
    
    # Eğitim geçmişini kaydet
    save_history(history, model_name)
    
    # Test seti değerlendirmesi
    metrics = evaluate_model(model, x_test, y_test, model_name)
    
    # Final epoch eğitim metriklerini de ekle
    metrics['final_train_accuracy'] = float(history.history['accuracy'][-1])
    metrics['final_train_loss'] = float(history.history['loss'][-1])
    metrics['final_val_accuracy'] = float(history.history['val_accuracy'][-1])
    metrics['final_val_loss'] = float(history.history['val_loss'][-1])
    metrics['overfitting_gap'] = float(
        history.history['accuracy'][-1] - history.history['val_accuracy'][-1]
    )
    
    # Metrikleri kaydet
    save_metrics(metrics, model_name)
    
    print(f"\n{'='*60}")
    print(f"  {model_name} - TAMAMLANDI")
    print(f"  Train Acc: {metrics['final_train_accuracy']:.4f} | "
          f"Val Acc: {metrics['final_val_accuracy']:.4f} | "
          f"Test Acc: {metrics['test_accuracy']:.4f}")
    print(f"  Overfitting Gap: {metrics['overfitting_gap']:.4f}")
    print(f"{'='*60}\n")
    
    return history, metrics


# ========================= VERİ AUGMENTATION =========================
def get_augmentation_layers():
    """
    Aşama 6 için veri çoğaltma (data augmentation) katmanlarını oluşturur.
    Flip, Rotation ve Zoom içerir (Translation hariç).
    """
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1), # %10 rastgele döndürme
        tf.keras.layers.RandomZoom(0.1),     # %10 rastgele yakınlaştırma
    ], name="data_augmentation")
    
    return data_augmentation

