# 📚 RAG PDF Akademik Asistan Projesi

## 🎯 Proje Amacı

Bu proje, kullanıcıların Türkçe soru sorarak İngilizce akademik PDF makalelerden **doğru, kaynaklı ve açıklayıcı cevaplar almasını sağlayan bir RAG (Retrieval-Augmented Generation) sistemidir.**

Bu sistem bir chatbot değil, **akademik araştırma asistanıdır.**

---

## 🧠 Temel Mantık

Kullanıcı Türkçe soru sorar → sistem:

1. **(Sohbet Hafızası)** Önceki mesajları hatırlayarak soruyu bağlama oturtur (Standalone Question).
2. **(Çeviri)** Soruyu İngilizce akademik arama sorgusuna çevirir (TR -> EN).
3. **(Hybrid Search + Reranking)** PDF makalelerden (Vektör + BM25) en alakalı parçaları bulur ve tekrar sıralar.
4. **(LLM Üretimi)** Bu parçaları LLM’e context olarak verir ve Türkçe, açıklayıcı, kaynaklı cevap üretir.
5. **(Fallback / Hallucination Kontrolü)** Eğer dokümanlarda bilgi yoksa uydurmaz, genel bilgisiyle cevap vereceğini belirtir.

---

## ⚙️ Kullanılan Teknolojiler

- Python
- LlamaIndex (RAG framework)
- OpenAI API (GPT-4o-mini)
- text-embedding-3-small
- Streamlit (web arayüz)
- PyMuPDF (Gelişmiş PDF okuma)
- python-dotenv

---

## 📁 Proje Yapısı

```text
rag_project/
│
├── data/                  # PDF akademik makaleler
├── storage/               # Vector index (embedding verileri)
│
├── ingest.py              # PDF → chunk → embedding → index oluşturma
├── rag_engine.py          # Retrieval + LLM + cevap üretimi
├── streamlit_app.py       # Kullanıcı arayüzü
├── config.py              # API key ve ayarlar
├── prompts.py             # Prompt şablonları (QA ve Condense)
├── debug_test.py          # Hata ayıklama ve test betiği
├── .env                   # OpenAI API key
└── project_context.md     # Proje dokümantasyonu (bu dosya)
```

---

## 🔄 Sistem Akışı

### 1. PDF Hazırlama (ingest aşaması)

- PDF’ler data/ klasöründen okunur
- Metin parçalarına (chunk) bölünür
- Embedding oluşturulur
- Vector index oluşturulup storage/ içine kaydedilir

---

### 2. Soru-Cevap Akışı

Kullanıcı soru sorar:


Türkçe soru


Sistem:

- (opsiyonel) Türkçe → İngilizce çeviri
- embedding ile en ilgili PDF parçalarını bulur
- sadece bu parçalar üzerinden cevap üretir
- Türkçe cevap döner
- kaynak gösterir

---

## 🌍 Cross-Lingual Yapı

- PDF’ler İngilizce
- Kullanıcı soruları Türkçe

Bu yüzden sistem:
- TR → EN query translation kullanabilir
- retrieval İngilizce semantic alanda yapılır
- cevap Türkçe üretilir

---

## 🧠 Halüsinasyon (Uydurma Bilgi) Kuralı

Sistem kesin olarak:

- sadece verilen context’i kullanır
- bilgi yoksa uydurma yapmaz

Eğer bilgi yoksa cevap:

> "Bu bilgi makalelerde bulunamadı."

---

## 📚 Cevap Stratejisi (Hybrid Mantık)

### Eğer bilgi varsa:
- makaleye dayalı cevap verilir

### Eğer bilgi eksikse:
- genel açıklama yapılabilir
- ama mutlaka şu eklenir:

> "Bu bilgi makalede geçmemektedir."

---

## 🧾 Kaynak (Citation) Sistemi

Her cevap:

- hangi PDF’den geldiğini gösterir
- file_name ve page bilgisi içerir

---

## 🖥 Streamlit Arayüzü

- kullanıcı soru sorar
- cevap görür
- kaynakları görür

---

## 🚧 Mevcut Durum

### Çalışan Özellikler (✅):
- **Hybrid Search**: Vector ve BM25 araması `QueryFusionRetriever` ile birleştirilmiş durumda.
- **Reranker (Yeniden Sıralama)**: `LLMRerank` ile sonuçlar eleniyor ve eşik değeri (5.0) uygulanıyor.
- **Sohbet Hafızası**: Son 4 mesajı hatırlayarak yeni soruları bağlama göre yeniden formüle etme yeteneği.
- **Query Translation**: Türkçe sorular otomatik olarak İngilizceye çevrilip aranıyor.
- **LLM Fallback**: Makalelerde bilgi yoksa sistem otomatik olarak genel bilgisiyle yanıt verme moduna geçiyor.
- **Gelişmiş Streamlit UI**: Çoklu PDF filtreleme, streaming yanıtlar ve detaylı debug expander'ları aktif.
- **Gelişmiş Ingestion**: PyMuPDF kullanımı ve satır birleştirme/boşluk silme gibi Text Cleaning işlemleri.

### Eksikler / İyileştirilmesi Gerekenler:
- Query translation (çeviri) promptu akademik bir dile daha fazla optimize edilebilir.
- Performans iyileştirmeleri (Latency'yi azaltmak için LLM Reranker yerine yerel model kullanımı eklenebilir).
- Satır içi (inline) citation (kaynak) gösterme yapısı (örn: [1], [2] formatında).

---

## 🎯 Nihai Hedef

> Kullanıcının Türkçe sorularını, İngilizce akademik makalelerden doğru şekilde çekip, kaynaklı ve açıklayıcı Türkçe cevaplar veren, hafızaya sahip bir araştırma asistanı oluşturmak.

---

## 🔮 Gelecek Geliştirmeler

- **Yerel Reranker Entegrasyonu**: Gecikmeleri (latency) düşürmek için `bge-reranker-base` gibi yerel modellere geçiş.
- **Daha İyi Citation Sistemi**: Yanıtların doğrudan ilgili kelimesinin yanına atıf numarası ekleme (Inline citations).
- **Gelişmiş Query Translation**: Kullanıcının sorusunu sadece çevirmek yerine, birden fazla varyasyon oluşturup RAG'a gönderme.

---

## ⚠️ ÖNEMLİ KURALLAR (AGENT İÇİN)

Bu projeyi değiştirirken:


- Gereksiz refactor yapma
- Basit ve debug edilebilir tut
- Over-engineering yapma