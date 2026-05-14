from llama_index.core import VectorStoreIndex, StorageContext, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from config import OPENAI_API_KEY
import os
import fitz
import base64
import re
from openai import OpenAI

PERSIST_DIR = "./storage"

def build_index():
    print("PDF'ler okunuyor ve Görseller Yapay Zeka (Vision) ile yorumlanıyor...")
    
    client = OpenAI(api_key=OPENAI_API_KEY)
    documents = []
    
    data_dir = "data"
    if os.path.exists(data_dir):
        for filename in os.listdir(data_dir):
            if not filename.lower().endswith(".pdf"):
                continue
                
            file_path = os.path.join(data_dir, filename)
            print(f"İşleniyor: {filename}")
            
            try:
                pdf = fitz.open(file_path)
                for page_num in range(len(pdf)):
                    page = pdf.load_page(page_num)
                    text = page.get_text()
                    
                    # Metin temizleme
                    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
                    text = re.sub(r'\n{3,}', '\n\n', text)
                    
                    # Görsel Çıkarma ve Vision API
                    pix = page.get_pixmap(dpi=100)
                    image_bytes = pix.tobytes("png")
                    base64_image = base64.b64encode(image_bytes).decode("utf-8")
                    
                    import time
                    max_retries = 3
                    vision_text = ""
                    
                    for attempt in range(max_retries):
                        try:
                            response = client.chat.completions.create(
                                model="gpt-4o-mini",
                                messages=[
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": "Bu sayfada herhangi bir grafik, tablo, harita veya şema var mı? Varsa içerdiği istatistiksel verileri ve anafikri çok detaylıca metin olarak özetle. Eğer sayfada kayda değer bir görsel veri yoksa veya sadece normal yazı/basit başlıklar varsa, kesinlikle sadece 'YOK' yaz."
                                            },
                                            {
                                                "type": "image_url",
                                                "image_url": {
                                                    "url": f"data:image/png;base64,{base64_image}"
                                                }
                                            }
                                        ]
                                    }
                                ],
                                max_tokens=400
                            )
                            vision_text = response.choices[0].message.content.strip()
                            
                            # TPM sınırını aşmamak için her istekten sonra 0.5 saniye bekle
                            time.sleep(0.5)
                            break # Başarılıysa döngüden çık
                            
                        except Exception as e:
                            error_msg = str(e).lower()
                            if "rate limit" in error_msg or "429" in error_msg:
                                print(f"  -> Rate limit aşıldı! 10 saniye bekleniyor... (Deneme {attempt+1}/{max_retries})")
                                time.sleep(10)
                                if attempt == max_retries - 1:
                                    print(f"  -> Sayfa {page_num+1} Vision Hatası (Zaman aşımı): {e}")
                            else:
                                print(f"  -> Sayfa {page_num+1} Vision Hatası: {e}")
                                break
                    
                    # Eğer model "YOK" demediyse, bu özeti metne ekle
                    if vision_text and "YOK" not in vision_text.upper() and len(vision_text) > 10:
                        print(f"  -> Sayfa {page_num+1} üzerinde görsel veri bulundu ve özetlendi.")
                        text += f"\n\n[GÖRSEL/GRAFİK ÖZETİ]:\n{vision_text}\n"
                    
                    doc = Document(
                        text=text,
                        metadata={
                            "file_name": filename,
                            "file_path": file_path,
                            "page_label": str(page_num + 1)
                        }
                    )
                    documents.append(doc)
                    
                pdf.close()
            except Exception as e:
                print(f"{filename} okunamadı: {e}")
    else:
        print("Uyarı: 'data' klasörü bulunamadı.")

    print("Chunking yapılıyor...")

    splitter = SentenceSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    nodes = splitter.get_nodes_from_documents(documents)

    print("Index oluşturuluyor...")

    embed_model = OpenAIEmbedding(
        api_key=OPENAI_API_KEY,
        model="text-embedding-3-small"
    )

    index = VectorStoreIndex(
        nodes,
        embed_model=embed_model
    )

    print("Kaydediliyor...")

    index.storage_context.persist(persist_dir=PERSIST_DIR)

    print("DONE ✔ Index hazır")


if __name__ == "__main__":
    build_index()