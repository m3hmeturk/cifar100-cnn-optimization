"""
ANA ÇALIŞTIRMA SCRIPTİ — Derin Öğrenme Modelleri Performans Karşılaştırması
============================================================================
CIFAR-100 Veri Seti üzerinde 6 farklı model mimarisinin sıralı eğitimi.

Kullanım:
    python main.py          # Tüm 6 modeli sırayla eğitir
    python main.py 1        # Sadece Model 1'i (FCNN) eğitir
    python main.py 3 5      # Sadece Model 3 ve 5'i eğitir
    python main.py --all    # Tüm modelleri eğitir (varsayılan)

Her model eğitildikten sonra:
  - Eğitim grafikleri → results/
  - Confusion matrix → results/
  - Classification report → results/
  - Metrikler (JSON) → results/
  
Son olarak compare_all.py ile tüm modeller karşılaştırılabilir.
"""

import sys
import os
import time
import json

# Proje kök dizinini Python path'e ekle
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import load_and_preprocess_data, RESULTS_DIR, EPOCHS
EPOCHS = 30  # Burayı ekleyerek dışarıdan gelen 50 değerini 30 ile ezdik.


def train_model(model_id, x_train, y_train, x_val, y_val, x_test, y_test):
    """
    Belirtilen model ID'sine göre modeli oluşturur, eğitir ve değerlendirir.
    
    Args:
        model_id: 1-6 arası model numarası
    
    Returns:
        metrics: Model metrikleri
    """
    from utils import train_and_evaluate
    
    start_time = time.time()
    
    if model_id == 1:
        from model_1_fcnn import build_model_1
        model = build_model_1()
        name = "Model_1_FCNN_Sade"
    elif model_id == 2:
        from model_2_cnn import build_model_2
        model = build_model_2()
        name = "Model_2_CNN_Sade"
    elif model_id == 3:
        from model_3_cnn_regularization import build_model_3
        model = build_model_3()
        name = "Model_3_CNN_L2_Regularization"
    elif model_id == 4:
        from model_4_cnn_dropout import build_model_4
        model = build_model_4()
        name = "Model_4_CNN_Dropout"
    elif model_id == 5:
        from model_5_cnn_batchnorm import build_model_5
        model = build_model_5()
        name = "Model_5_CNN_BatchNorm"
    elif model_id == 6:
        from model_6_cnn_augmentation import build_model_6
        model = build_model_6()
        name = "Model_6_CNN_Augmentation"
    else:
        raise ValueError(f"Geçersiz model ID: {model_id}. 1-6 arası olmalı.")
    
    history, metrics = train_and_evaluate(
        model, name,
        x_train, y_train, x_val, y_val, x_test, y_test,
        epochs=EPOCHS
    )
    
    elapsed = time.time() - start_time
    metrics['training_time_seconds'] = round(elapsed, 1)
    print(f"  Egitim suresi: {elapsed/60:.1f} dakika")
    
    # Metrikleri güncelle (süre bilgisiyle)
    metrics_path = os.path.join(RESULTS_DIR, f"{name}_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return metrics


def main():
    """Ana fonksiyon: komut satırı argümanlarına göre modelleri eğitir."""
    
    print("=" * 70)
    print("  DERIN OGRENME MODELLERI PERFORMANS KARSILASTIRMASI")
    print("  CIFAR-100 Veri Seti - 6 Farkli Model Mimarisi")
    print("=" * 70)
    
    # Hangi modellerin eğitileceğini belirle
    if len(sys.argv) > 1 and sys.argv[1] != '--all':
        model_ids = [int(x) for x in sys.argv[1:]]
    else:
        model_ids = [1, 2, 3, 4, 5, 6]
    
    print(f"\nEgitilecek modeller: {model_ids}")
    print(f"Epoch sayisi: {EPOCHS}")
    print(f"Sonuclar kaydedilecek: {RESULTS_DIR}")
    
    # Veri setini bir kez yükle (tüm modeller aynı veriyi kullanır)
    x_train, y_train, x_val, y_val, x_test, y_test = load_and_preprocess_data()
    
    # Her modeli sırayla eğit
    all_metrics = []
    total_start = time.time()
    
    for i, model_id in enumerate(model_ids):
        print(f"\n{'*'*70}")
        print(f"  [{i+1}/{len(model_ids)}] Model {model_id} egitiliyor...")
        print(f"{'*'*70}")
        
        try:
            metrics = train_model(
                model_id, x_train, y_train, x_val, y_val, x_test, y_test
            )
            all_metrics.append(metrics)
        except Exception as e:
            print(f"\n  [HATA] Model {model_id} egitiminde hata: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Toplam süre
    total_elapsed = time.time() - total_start
    
    # Özet tablo
    print(f"\n\n{'='*70}")
    print(f"  TUM EGITIMLER TAMAMLANDI - Toplam sure: {total_elapsed/60:.1f} dakika")
    print(f"{'='*70}\n")
    
    print(f"{'Model':<35} {'Test Acc':>10} {'Train Acc':>10} {'Gap':>8} {'Sure':>8}")
    print("-" * 75)
    for m in all_metrics:
        print(f"{m['model_name']:<35} "
              f"{m['test_accuracy']:>9.4f} "
              f"{m['final_train_accuracy']:>9.4f} "
              f"{m['overfitting_gap']:>7.4f} "
              f"{m.get('training_time_seconds', 0)/60:>6.1f}dk")
    
    # Tüm metrikleri tek dosyaya kaydet
    summary_path = os.path.join(RESULTS_DIR, "all_metrics_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n  [OK] Tum metrikler kaydedildi: {summary_path}")
    
    print(f"\n  Karsilastirma grafikleri icin calistir: python compare_all.py")


if __name__ == "__main__":
    main()
