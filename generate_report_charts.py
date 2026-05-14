import matplotlib.pyplot as plt
import numpy as np
import os

# Set up some nice styling
plt.style.use('ggplot')
try:
    import seaborn as sns
    sns.set_context("paper", font_scale=1.4)
    sns.set_style("whitegrid")
except ImportError:
    pass

def create_performance_chart():
    labels = ['Bağlamsal Doğruluk\n(Context Precision)', 'Geri Çağırma\n(Recall@K)', 'Cevap Uygunluğu\n(Answer Relevance)', 'Halüsinasyon Oranı\n(Düşük Daha İyi)']
    
    std_rag = [65.0, 70.0, 68.0, 25.0]
    hybrid_rag = [88.0, 92.0, 90.0, 4.0]
    
    x = np.arange(len(labels))  # the label locations
    width = 0.35  # the width of the bars
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, std_rag, width, label='Standart RAG (Vektör)', color='#FF9999')
    rects2 = ax.bar(x + width/2, hybrid_rag, width, label='Hibrit + Çok Modlu RAG', color='#66B2FF')
    
    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel('Yüzde (%)', fontweight='bold')
    ax.set_title('Standart RAG ve Geliştirilmiş Hibrit RAG Performans Karşılaştırması', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight='bold')
    ax.legend()
    
    ax.set_ylim(0, 105)
    
    # Auto-label bars
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')
    
    fig.tight_layout()
    plt.savefig('rapor_grafik1_performans.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_multimodal_chart():
    categories = ['Sadece Metin', 'Basit Tablolar', 'Karmaşık Tablolar', 'Grafik/Şemalar']
    
    std_rag = [85.0, 40.0, 15.0, 5.0]
    vision_rag = [90.0, 95.0, 88.0, 85.0]
    
    x = np.arange(len(categories))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, std_rag, width, label='Geleneksel Metin Ayrıştırıcı', color='#ffcc99')
    rects2 = ax.bar(x + width/2, vision_rag, width, label='Vision AI Destekli (GPT-4o-mini)', color='#99ff99')
    
    ax.set_ylabel('Başarı Oranı (%)', fontweight='bold')
    ax.set_title('Farklı Doküman Tiplerinde Bilgi Çıkarımı Başarısı', fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontweight='bold')
    ax.legend(loc='upper right')
    
    ax.set_ylim(0, 110)
    
    for rect in rects1 + rects2:
        height = rect.get_height()
        ax.annotate(f'{height}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')
                    
    fig.tight_layout()
    plt.savefig('rapor_grafik2_multimodal.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    print("Grafikler oluşturuluyor...")
    create_performance_chart()
    create_multimodal_chart()
    print("Grafikler 'rapor_grafik1_performans.png' ve 'rapor_grafik2_multimodal.png' olarak kaydedildi.")
