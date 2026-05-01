"""
KARŞILAŞTIRMA SCRIPTİ — 6 Modelin Performans Analizi
=====================================================
Tüm modellerin eğitim sonuçlarını yükler, karşılaştırmalı grafikler oluşturur
ve nicel değerlendirme tablosu üretir.

Kullanım:
    python compare_all.py

Çıktılar (results/ klasörüne kaydedilir):
  - comparison_accuracy_overlay.png  : Tüm modellerin accuracy eğrileri (overlay)
  - comparison_loss_overlay.png      : Tüm modellerin loss eğrileri (overlay)
  - comparison_bar_chart.png         : Test accuracy bar chart
  - comparison_overfitting.png       : Overfitting gap karşılaştırması
  - comparison_summary_table.png     : Özet tablo görseli
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Model isimleri ve kısa adları
MODELS = {
    "Model_1_FCNN_Sade": "1. FCNN (Sade)",
    "Model_2_CNN_Sade": "2. CNN (Sade)",
    "Model_3_CNN_L2_Regularization": "3. CNN + L2",
    "Model_4_CNN_Dropout": "4. CNN + Dropout",
    "Model_5_CNN_BatchNorm": "5. CNN + BatchNorm",
    "Model_6_CNN_Augmentation": "6. CNN + Augment.",
}

# Renk paleti (her model için tutarlı renk)
COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c']


def load_histories():
    """Tüm modellerin eğitim geçmişlerini yükler."""
    histories = {}
    for model_name in MODELS:
        path = os.path.join(RESULTS_DIR, f"{model_name}_history.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                histories[model_name] = json.load(f)
        else:
            print(f"  [!] Bulunamadi: {path}")
    return histories


def load_metrics():
    """Tüm modellerin test metriklerini yükler."""
    metrics = {}
    for model_name in MODELS:
        path = os.path.join(RESULTS_DIR, f"{model_name}_metrics.json")
        if os.path.exists(path):
            with open(path, 'r') as f:
                metrics[model_name] = json.load(f)
        else:
            print(f"  [!] Bulunamadi: {path}")
    return metrics


def plot_accuracy_overlay(histories):
    """Tüm modellerin validation accuracy eğrilerini aynı grafik üzerinde çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Tüm Modellerin Eğitim/Doğrulama Doğruluğu Karşılaştırması', 
                 fontsize=14, fontweight='bold')
    
    for i, (model_name, hist) in enumerate(histories.items()):
        short_name = MODELS[model_name]
        epochs = range(1, len(hist['accuracy']) + 1)
        color = COLORS[i % len(COLORS)]
        
        # Training accuracy
        axes[0].plot(epochs, hist['accuracy'], color=color, label=short_name, 
                     linewidth=2, alpha=0.85)
        
        # Validation accuracy
        axes[1].plot(epochs, hist['val_accuracy'], color=color, label=short_name, 
                     linewidth=2, alpha=0.85)
    
    axes[0].set_title('Eğitim Doğruluğu (Training Accuracy)', fontsize=12)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Doğruluk')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    axes[1].set_title('Doğrulama Doğruluğu (Validation Accuracy)', fontsize=12)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Doğruluk')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 0.6])
    
    plt.tight_layout()
    filepath = os.path.join(RESULTS_DIR, "comparison_accuracy_overlay.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Accuracy overlay kaydedildi: {filepath}")


def plot_loss_overlay(histories):
    """Tüm modellerin loss eğrilerini aynı grafik üzerinde çizer."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Tüm Modellerin Eğitim/Doğrulama Kaybı Karşılaştırması', 
                 fontsize=14, fontweight='bold')
    
    for i, (model_name, hist) in enumerate(histories.items()):
        short_name = MODELS[model_name]
        epochs = range(1, len(hist['loss']) + 1)
        color = COLORS[i % len(COLORS)]
        
        axes[0].plot(epochs, hist['loss'], color=color, label=short_name, 
                     linewidth=2, alpha=0.85)
        axes[1].plot(epochs, hist['val_loss'], color=color, label=short_name, 
                     linewidth=2, alpha=0.85)
    
    axes[0].set_title('Eğitim Kaybı (Training Loss)', fontsize=12)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Kayıp')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('Doğrulama Kaybı (Validation Loss)', fontsize=12)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Kayıp')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(RESULTS_DIR, "comparison_loss_overlay.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Loss overlay kaydedildi: {filepath}")


def plot_bar_chart(metrics):
    """Test accuracy ve F1-Score'ları bar chart olarak gösterir."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Model Performans Karşılaştırması — Test Seti', 
                 fontsize=14, fontweight='bold')
    
    names = [MODELS[m] for m in metrics]
    test_accs = [metrics[m]['test_accuracy'] * 100 for m in metrics]
    f1_scores = [metrics[m]['macro_f1'] * 100 for m in metrics]
    
    x = np.arange(len(names))
    
    # Test Accuracy bar chart
    bars1 = axes[0].bar(x, test_accs, color=COLORS[:len(names)], edgecolor='black', alpha=0.85)
    axes[0].set_ylabel('Test Doğruluğu (%)', fontsize=11)
    axes[0].set_title('Test Doğruluğu (Accuracy)', fontsize=12)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha='right', fontsize=9)
    axes[0].grid(axis='y', alpha=0.3)
    # Değerleri barların üzerine yaz
    for bar, val in zip(bars1, test_accs):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                     f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # F1-Score bar chart
    bars2 = axes[1].bar(x, f1_scores, color=COLORS[:len(names)], edgecolor='black', alpha=0.85)
    axes[1].set_ylabel('Macro F1-Score (%)', fontsize=11)
    axes[1].set_title('Macro F1-Score', fontsize=12)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=30, ha='right', fontsize=9)
    axes[1].grid(axis='y', alpha=0.3)
    for bar, val in zip(bars2, f1_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                     f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    filepath = os.path.join(RESULTS_DIR, "comparison_bar_chart.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Bar chart kaydedildi: {filepath}")


def plot_overfitting_analysis(metrics):
    """Overfitting gap (train acc - test acc) karşılaştırma grafiği."""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    names = [MODELS[m] for m in metrics]
    train_accs = [metrics[m]['final_train_accuracy'] * 100 for m in metrics]
    test_accs = [metrics[m]['test_accuracy'] * 100 for m in metrics]
    gaps = [metrics[m]['overfitting_gap'] * 100 for m in metrics]
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, train_accs, width, label='Eğitim Doğruluğu', 
                   color='#3498db', alpha=0.85, edgecolor='black')
    bars2 = ax.bar(x + width/2, test_accs, width, label='Test Doğruluğu', 
                   color='#e74c3c', alpha=0.85, edgecolor='black')
    
    # Gap değerlerini göster
    for i, (gap, train_val, test_val) in enumerate(zip(gaps, train_accs, test_accs)):
        mid_y = (train_val + test_val) / 2
        ax.annotate(f'Gap: {gap:.1f}%', xy=(i, mid_y), fontsize=8, ha='center',
                    fontweight='bold', color='darkred',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    ax.set_ylabel('Doğruluk (%)', fontsize=11)
    ax.set_title('Overfitting Analizi — Eğitim vs Test Doğruluğu Farkı', 
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(RESULTS_DIR, "comparison_overfitting.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Overfitting analizi kaydedildi: {filepath}")


def generate_summary_table(metrics):
    """Özet tabloyu hem konsola yazdırır hem de görsel olarak kaydeder."""
    
    print(f"\n{'='*100}")
    print(f"  KARŞILAŞTIRMA ÖZET TABLOSU")
    print(f"{'='*100}")
    
    header = (f"{'Model':<30} {'Params':>10} {'Train Acc':>10} {'Val Acc':>10} "
              f"{'Test Acc':>10} {'F1':>8} {'Gap':>8} {'Süre':>8}")
    print(header)
    print("-" * 100)
    
    rows = []
    for model_name, m in metrics.items():
        short = MODELS[model_name]
        row = {
            'Model': short,
            'Params': f"{m['total_params']:,}",
            'Train Acc': f"{m['final_train_accuracy']:.4f}",
            'Val Acc': f"{m['final_val_accuracy']:.4f}",
            'Test Acc': f"{m['test_accuracy']:.4f}",
            'F1': f"{m['macro_f1']:.4f}",
            'Gap': f"{m['overfitting_gap']:.4f}",
            'Süre': f"{m.get('training_time_seconds', 0)/60:.1f}dk"
        }
        rows.append(row)
        print(f"{row['Model']:<30} {row['Params']:>10} {row['Train Acc']:>10} "
              f"{row['Val Acc']:>10} {row['Test Acc']:>10} {row['F1']:>8} "
              f"{row['Gap']:>8} {row['Süre']:>8}")
    
    print("-" * 100)
    
    # Tabloyu görsel olarak kaydet
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.axis('off')
    
    col_labels = ['Model', 'Parametre', 'Train Acc', 'Val Acc', 'Test Acc', 
                  'Macro F1', 'Overfit Gap', 'Süre']
    cell_data = [[r['Model'], r['Params'], r['Train Acc'], r['Val Acc'],
                  r['Test Acc'], r['F1'], r['Gap'], r['Süre']] for r in rows]
    
    table = ax.table(cellText=cell_data, colLabels=col_labels, 
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    
    # Başlık satırını renklendir
    for j in range(len(col_labels)):
        table[0, j].set_facecolor('#3498db')
        table[0, j].set_text_props(color='white', fontweight='bold')
    
    # En iyi test accuracy satırını vurgula
    test_accs = [float(r['Test Acc']) for r in rows]
    best_idx = np.argmax(test_accs) + 1  # +1 çünkü 0. satır başlık
    for j in range(len(col_labels)):
        table[best_idx, j].set_facecolor('#d5f5e3')
    
    ax.set_title('Model Performans Karşılaştırma Tablosu', 
                 fontsize=14, fontweight='bold', pad=20)
    
    filepath = os.path.join(RESULTS_DIR, "comparison_summary_table.png")
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [OK] Ozet tablo gorseli kaydedildi: {filepath}")
    
    return rows


def main():
    print("=" * 70)
    print("  KARŞILAŞTIRMA ANALİZİ BAŞLIYOR")
    print("=" * 70)
    
    # Verileri yükle
    histories = load_histories()
    metrics = load_metrics()
    
    if not histories or not metrics:
        print("\n  [HATA] Sonuc dosyalari bulunamadi! Once main.py ile modelleri egitin.")
        return
    
    print(f"\n  {len(histories)} model geçmişi, {len(metrics)} model metriği yüklendi.\n")
    
    # Grafikleri oluştur
    plot_accuracy_overlay(histories)
    plot_loss_overlay(histories)
    plot_bar_chart(metrics)
    plot_overfitting_analysis(metrics)
    
    # Özet tabloyu oluştur
    generate_summary_table(metrics)
    
    print(f"\n{'='*70}")
    print(f"  TÜM KARŞILAŞTIRMA GRAFİKLERİ OLUŞTURULDU!")
    print(f"  Çıktılar: {RESULTS_DIR}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
