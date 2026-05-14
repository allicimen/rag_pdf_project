import streamlit as st
import os
import time

from rag_engine import RAGEngine
from ingest import build_index

# -----------------------
# PAGE CONFIG
# -----------------------
st.set_page_config(
    page_title="RAG PDF Assistant",
    layout="wide"
)

# -----------------------
# RAG ENGINE
# -----------------------
@st.cache_resource
def load_engine():
    return RAGEngine()

engine = load_engine()

# -----------------------
# SESSION STATE (Chat History)
# -----------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------
# SIDEBAR (Multi-PDF Seçimi ve Yükleme)
# -----------------------
with st.sidebar:
    st.header(":material/library_books: Makale Yönetimi")
    
    # PDF Yükleme Alanı
    uploaded_file = st.file_uploader("Yeni Makale Yükle", type=["pdf"], help="Yüklenen makale anında analiz edilip sisteme dahil edilir.")
    if uploaded_file is not None:
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", uploaded_file.name)
        
        # Eğer dosya zaten yoksa işlemi yap (aynı dosyayı tekrar yüklemeyi engellemek için)
        if not os.path.exists(file_path):
            with st.spinner(f"'{uploaded_file.name}' okunuyor ve yapay zeka için dizinleniyor (Bu biraz sürebilir)..."):
                # 1. Dosyayı kaydet
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # 2. Vektör Index'i Yeniden Oluştur (ingest.py)
                build_index()
                
                # 3. Engine'in yeni dosyaları görmesi için önbelleği (cache) temizle
                st.cache_resource.clear()
                
                st.success("✅ Makale başarıyla analiz edildi ve sisteme eklendi!")
                time.sleep(1.5)
                st.rerun()
                
    st.divider()
    st.subheader(":material/filter_alt: Filtreleme")
    
    # Tüm PDF dosyalarını RAGEngine üzerinden al
    all_pdfs = engine._pdf_files if engine._pdf_files else []
    
    selected_pdfs = st.multiselect(
        "Hangi makalelerde arama yapılsın?",
        options=all_pdfs,
        default=all_pdfs,
        help="Sadece seçili makalelerden cevap aranır."
    )
    
    st.divider()
    if st.button("Sohbeti Temizle", icon=":material/delete:"):
        st.session_state.messages = []
        st.rerun()

# -----------------------
# TITLE
# -----------------------
st.title(":material/science: RAG PDF Assistant")
st.caption("PDF makalelerine soru sorabilirsin. Makalelerde cevap yoksa genel bilgiden yanıtlanır.")

# -----------------------
# RENDER CHAT HISTORY OR EMPTY STATE
# -----------------------
if not st.session_state.messages:
    # Boş ekran (Empty State) karşılama mesajı
    st.info("👋 **Merhaba!** Yüklü akademik makalelerinizi analiz etmeye hazırım. Aşağıdaki konularda sorular sorabilirsiniz:")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("> *Bu makalenin temel araştırma sorusu nedir?*")
        st.markdown("> *Çalışmada hangi metodoloji kullanılmış?*")
    with col2:
        st.markdown("> *Elde edilen ana bulgular nelerdir?*")
        st.markdown("> *Yazarların önerdiği gelecek çalışmalar neler?*")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Eğer asistan mesajıysa ve meta veri varsa göster (Kaynaklar, Debug vs)
            if msg["role"] == "assistant" and "result" in msg:
                result = msg["result"]
                
                if result.get("route") == "DEEP":
                    st.info("🧠 **Derin Tarama Modu:** Bu cevap için çoklu makale analizi (12 chunk) yapıldı.")
                
                if result.get("source_type") == "rag":
                    st.success("✅ Bu cevap PDF makalelerinden üretildi.")
                    if result.get("sources"):
                        for i, source in enumerate(result["sources"]):
                            with st.expander(f"📄 {source['file']} | Sayfa: {source['page']}"):
                                st.caption("**Kullanılan chunk:**")
                                st.markdown(f"> *{source.get('snippet', '—')}*")
                elif result.get("source_type") == "force_llm":
                    st.info("🧠 **Kullanıcı talebi:** Bu cevap LLM'nin genel bilgisiyle üretildi (makale aranmadı).")
                elif result.get("source_type") == "llm":
                    st.warning("⚠️ Bu bilgi makalelerden değil, LLM modelinden cevap verildi.")
                elif result.get("source_type") == "chat":
                    pass # Günlük sohbette kutucuk gösterme

                with st.expander("🔍 Debug: Retrieval Bilgisi"):
                    st.caption(f"**Seçilen Rota:** {result.get('route', 'FAST')}")
                    st.caption(f"**EN query:** {result.get('translated_query', '-')}")
                    st.caption(f"**Cevap kaynağı:** {result.get('source_type', '-')}")

# -----------------------
# CHAT INPUT
# -----------------------
if prompt := st.chat_input("Örn: Transformer architecture nasıl çalışıyor?"):
    
    # Kullanıcı mesajını ekle ve göster
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Asistan cevabı
    with st.chat_message("assistant"):
        with st.spinner("Analiz ediliyor..."):
            
            # Multi-PDF filtresi ve Chat Memory (Sohbet Geçmişi)
            # Eğer hiçbir şey seçilmediyse boş liste döner, ask() içinde "PDF bulunamadı"ya düşer
            allowed_files = selected_pdfs if selected_pdfs else None
            
            # Tüm geçmişi gönder, engine_ask içinde son 4 tanesi alınacak
            result = engine.ask(
                prompt, 
                allowed_files=allowed_files,
                chat_history=st.session_state.messages
            )
            
            # Cevabı akıcı (streaming) şekilde yazdır
            full_answer = st.write_stream(result["answer_stream"])

            # ─── Gerçek kaynak tipi tespiti ───────────────────────────────────────
            # En güvenilir yöntem: source_meta'ya değil, GERÇEKTE gösterilen metne bak.
            # Eğer LLM fallback devreye girdiyse metin bunları içerir:
            _LLM_RESPONSE_SIGNALS = [
                "makalelerde bu konuya özel olarak rastlamadım",
                "genel bilgime göre",
                "makalelerde bu konuda bilgi bulunmamaktadır",
                "makalelerde yer almamaktadır",
                "bu bilgi makalelerde bulunamadı",
                "bu tür tarihsel konulara odaklanmayan",
            ]
            answer_lower = (full_answer or "").lower()
            is_actually_llm = any(sig in answer_lower for sig in _LLM_RESPONSE_SIGNALS)

            # Öncelik: içerik tespiti > source_meta > source_type
            if is_actually_llm:
                actual_source_type = "llm"
            else:
                actual_source_type = (
                    result.get("source_meta", {}).get("actual_type")
                    or result.get("source_type", "rag")
                )
            # ──────────────────────────────────────────────────────────────────────

            # Kaynak tipi göstergesi ve Expandable view
            if result.get("route") == "DEEP":
                st.info("🧠 **Derin Tarama Modu:** Bu cevap için çoklu makale analizi (12 chunk) yapıldı.")
                
            if actual_source_type == "rag":
                st.success("✅ Bu cevap PDF makalelerinden üretildi.")
                if result.get("sources"):
                    for i, source in enumerate(result["sources"]):
                        with st.expander(f"📄 {source['file']} | Sayfa: {source['page']}"):
                            st.caption("**Kullanılan chunk:**")
                            st.markdown(f"> *{source.get('snippet', '—')}*")
                            
            elif actual_source_type == "force_llm":
                st.info("🧠 **Kullanıcı talebi:** Bu cevap LLM'nin genel bilgisiyle üretildi (makale aranmadı).")
            elif actual_source_type == "llm":
                st.warning("⚠️ Bu bilgi makalelerden değil, LLM modelinden cevap verildi.")
            elif actual_source_type == "chat":
                pass # Sohbet ise kutucuk gösterme

            with st.expander("🔍 Debug: Retrieval Bilgisi"):
                st.caption(f"**Seçilen Rota:** {result.get('route', 'FAST')}")
                st.caption(f"**EN query:** {result.get('translated_query', '-')}")
                st.caption(f"**Cevap kaynağı:** {actual_source_type}")

        # Session state'e kaydet (UI yenilenince geçmiş silinmesin diye)
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_answer,
            "result": result
        })