from llama_index.core import (
    StorageContext,
    load_index_from_storage,
    PromptTemplate,
    Settings,
    get_response_synthesizer,
    QueryBundle
)

from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank

from config import OPENAI_API_KEY
from prompts import QA_PROMPT, CONDENSE_PROMPT_TEMPLATE

import os


# Reranker score'u üzerinden eşik (BGE Reranker için -2.0 daha güvenli bir sınır)
RELEVANCE_THRESHOLD = -2.0


class RAGEngine:

    def __init__(self, persist_dir="./storage"):

        self.persist_dir = persist_dir

        # -----------------------
        # LLM
        # -----------------------
        self.llm = OpenAI(
            api_key=OPENAI_API_KEY,
            model="gpt-4o-mini"
        )

        # -----------------------
        # EMBEDDING MODEL
        # -----------------------
        self.embed_model = OpenAIEmbedding(
            api_key=OPENAI_API_KEY,
            model="text-embedding-3-small"
        )

        # -----------------------
        # GLOBAL SETTINGS (kritik: query sırasında doğru model kullanılsın)
        # -----------------------
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model

        # -----------------------
        # LOAD INDEX
        # -----------------------
        self.index = self._load_index()

        # -----------------------
        # PROMPT TEMPLATE (RAG için) -> Artık prompts.py'den geliyor
        # -----------------------

        # -----------------------
        # HYBRID RETRIEVER (Vector + BM25)
        # -----------------------
        # Havuzu büyük tutuyoruz (top_k=20) ki filtrelemelerde ve DEEP modda sonuçsuz kalmayalım
        vector_retriever = self.index.as_retriever(similarity_top_k=20)
        
        # BM25 için docstore gerekli
        bm25_retriever = BM25Retriever.from_defaults(
            docstore=self.index.docstore,
            similarity_top_k=20
        )

        self._retriever = QueryFusionRetriever(
            [vector_retriever, bm25_retriever],
            similarity_top_k=20,
            num_queries=1,
            mode="reciprocal_rerank"
        )

        # -----------------------
        # RERANKER (Yerel Model - Sadece bir kez yüklenir)
        # -----------------------
        self.reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=12)

        # -----------------------
        # SYNTHESIZER (Cevap Üretici)
        # -----------------------
        self._synthesizer = get_response_synthesizer(
            response_mode="compact",
            text_qa_template=QA_PROMPT,
            streaming=True
        )

        # -----------------------
        # PDF DOSYA LİSTESİ (sistem soruları için)
        # -----------------------
        self._pdf_files = self._get_pdf_files()

    # -----------------------
    # LOAD INDEX
    # -----------------------
    def _load_index(self):

        if not os.path.exists(self.persist_dir):

            raise ValueError(
                "Index bulunamadı. Önce ingest.py çalıştır."
            )

        storage_context = StorageContext.from_defaults(
            persist_dir=self.persist_dir
        )

        return load_index_from_storage(storage_context)

    # -----------------------
    # CONDENSE QUESTION (Sohbet Hafızası)
    # -----------------------
    def _condense_question(self, question: str, chat_history: list) -> str:
        if not chat_history:
            return question

        # Sadece son 4 mesajı alıp context oluştur
        recent_history = chat_history[-4:]
        history_text = "\n".join(
            f"{msg['role'].capitalize()}: {msg['content']}" 
            for msg in recent_history
        )

        prompt = CONDENSE_PROMPT_TEMPLATE.format(
            chat_history=history_text,
            question=question
        )
        
        result = self.llm.complete(prompt)
        condensed = str(result).strip()
        return condensed

    # -----------------------
    # ROUTER (Dinamik Yönlendirici)
    # -----------------------
    def _route_query(self, question: str) -> str:
        prompt = f"""
        Aşağıdaki kullanıcı sorusunu analiz et.
        1. Eğer soru sadece selamlaşma, hal hatır sorma, teşekkür veya günlük sohbet ise ("merhaba", "nasılsın", "teşekkürler", vb.) 'CHAT' yaz.
        2. Eğer soru aşağıdaki durumlardan BİRİNİ kapsıyorsa 'DEEP' yaz:
           - Birden fazla makalenin karşılaştırılması ("farklılıkları", "kıyasla", "tüm makalelerde" gibi)
           - Bir yöntemin/algoritmanın/modelin makalede NASIL kullanıldığı, uygulandığı veya test edildiği ("nasıl kullanılmış", "nasıl uygulanmış", "metodoloji", "yaklaşım", "yöntem", "model nasıl" gibi)
           - Bir makalenin araştırma tasarımını, deneysel kurulumunu veya bulgularını derinlemesine anlama gerektiren sorular
        3. Eğer soru spesifik bir tanım, kısa bir bilgi veya tek bir kavramla ilgiliyse 'FAST' yaz.
        Sadece 'CHAT', 'DEEP' veya 'FAST' kelimelerinden birini cevap olarak ver. Asla başka bir şey yazma.
        
        Soru: {question}
        """
        result = self.llm.complete(prompt)
        route = str(result).strip().upper()
        if "CHAT" in route:
            return "CHAT"
        if "DEEP" in route:
            return "DEEP"
        return "FAST"

    # -----------------------
    # QUERY TRANSLATOR (TR -> EN)
    # -----------------------
    def _translate_to_english(self, question: str) -> str:
        prompt = (
            "You are an academic search query translator. "
            "Translate the following question into English, preserving the academic context. "
            "IMPORTANT: If the question asks HOW something is used/applied/implemented IN THE PAPER or STUDY, "
            "make sure the translation includes phrases like 'in the study', 'in the paper', 'in the research', 'methodology'. "
            "Return ONLY the translated English question, nothing else.\n\n"
            f"Question: {question}"
        )
        result = self.llm.complete(prompt)
        return str(result).strip()

    # -----------------------
    # PDF DOSYA LİSTESİ
    # -----------------------
    def _get_pdf_files(self) -> list:
        data_dir = os.path.join(self.persist_dir.replace("storage", ""), "data")
        # Alternatif: her zaman ./data klasörüne bak
        for candidate in ["./data", "../data", data_dir]:
            if os.path.exists(candidate):
                return [
                    f for f in os.listdir(candidate)
                    if f.lower().endswith(".pdf")
                ]
        return []

    # -----------------------
    # LLM GENEL BİLGİ CEVABI (PDF yoksa fallback)
    # -----------------------
    def _ask_llm_directly(self, question: str, allowed_files: list = None):

        # Sistem hakkında bilgi: yüklü/seçili PDF listesi
        pdf_list = allowed_files if allowed_files is not None else self._pdf_files
        
        if pdf_list:
            files_context = (
                f"Sistemde/seçili olan PDF makaleleri ({len(pdf_list)} adet):\n"
                + "\n".join(f"  - {f}" for f in pdf_list)
                + "\n\n"
            )
        else:
            files_context = ""

        prompt = (
            "Sen genel ve çok bilgili bir yapay zeka asistanısın. "
            "Kullanıcının sorduğu spesifik bilgi yüklenen makalelerde BULUNAMADI. "
            "Cevabına başlarken açıkça 'Makalelerde bu konuya özel olarak rastlamadım ancak genel bilgime göre...' diyerek konuyu açıkla.\n\n"
            f"{files_context}"
            f"Soru: {question}\n\n"
            "Cevap:"
        )
        
        # Jeneratör (Streaming)
        def gen():
            for chunk in self.llm.stream_complete(prompt):
                yield chunk.delta

        return gen()

    # -----------------------
    # LLM DOĞRUDAN CEVAP (Kullanıcı açıkça LLM istedi)
    # -----------------------
    def _ask_llm_general(self, question: str):
        """Kullanıcının 'LLM'den cevap ver' gibi explicit talimat verdiği durumlar için.
        'Makalelerde bulunamadı' ön eki OLMADAN doğrudan ve kapsamlı cevap verir."""

        prompt = (
            "Sen çok bilgili bir akademik asistanısın. "
            "Kullanıcı aşağıdaki soruyu doğrudan senden (genel bilginden) cevaplamanı istiyor. "
            "Soruyu kapsamlı, açıklayıcı ve Türkçe olarak yanıtla.\n\n"
            f"Soru: {question}\n\n"
            "Cevap:"
        )
        
        def gen():
            for chunk in self.llm.stream_complete(prompt):
                yield chunk.delta

        return gen()

    # -----------------------
    # DEEP MODE: Makale Bazlı Sentez
    # -----------------------
    def _synthesize_per_paper(self, original_question: str, reranked_nodes: list, all_pdfs: list):
        """DEEP modda chunk'ları makale bazında gruplar ve LLM'in her PDF için ayrı analiz yapmasını sağlar."""
        from collections import defaultdict

        # Chunk'ları makale adına göre grupla
        paper_chunks = defaultdict(list)
        for node in reranked_nodes:
            fname = node.node.metadata.get("file_name", "unknown")
            paper_chunks[fname].append(node.node.text[:600].strip())

        # Bulunan makaleleri yapılandırılmış context'e dönüştür
        context_by_paper = ""
        for fname, chunks in paper_chunks.items():
            context_by_paper += f"\n\n{'='*60}\nMAKALE: {fname}\n{'='*60}\n"
            context_by_paper += "\n...\n".join(chunks)

        # Hiç chunk bulunamayan makaleler (retrieval'da ilgili içerik yoktu)
        missing_papers = [p for p in all_pdfs if p not in paper_chunks]
        missing_note = ""
        if missing_papers:
            missing_note = (
                "\n\nNOT: Aşağıdaki makalelerde bu konuyla ilgili anlamlı içerik retrieval aşamasında BULUNAMADI:\n"
                + "\n".join(f"  - {p}" for p in missing_papers)
            )

        # Tüm makale listesini derle (chunk bulunan + bulunamayan)
        all_papers_status = ""
        for fname in all_pdfs:
            if fname in paper_chunks:
                all_papers_status += f"  ✅ {fname}  → ilgili içerik BULUNDU\n"
            else:
                all_papers_status += f"  ❌ {fname}  → ilgili içerik BULUNAMADI\n"

        prompt = f"""Aşağıda farklı akademik makalelerden alınan metin parçaları, MAKALE BAZINDA gruplandırılmış olarak verilmiştir.
{context_by_paper}
{missing_note}

SİSTEMDEKİ TÜM MAKALELER VE DURUMU:
{all_papers_status}

Kullanıcı sorusu: {original_question}

GÖREV (ÇOK ÖNEMLİ):
Yukarıdaki "SİSTEMDEKİ TÜM MAKALELER" listesindeki HER MAKALE için ayrı bir bölüm yaz.
Hiçbir makaleyi atlama. ✅ olanlar için context'ten bilgi çıkar, ❌ olanlar için "Bu makalede bu konuya dair içerik tespit edilemedi." yaz.

FORMAT (tam olarak bu şekilde kullan):

📄 **[makale_adı]**
[İçerik buraya]

---

📄 **[diğer_makale_adı]**
[İçerik buraya]

KURALLAR:
- Sistemdeki TÜM makaleler için bölüm yaz — hiçbirini atlama.
- Cevabını HER ZAMAN Türkçe yaz.
- SADECE verilen context'i kullan, asla uydurma.
- Her bölümde makale adını köşeli parantez içinde belirt.

Cevap:
"""

        def gen():
            for chunk in self.llm.stream_complete(prompt):
                yield chunk.delta

        # Kaynak listesi (tüm makaleler, bulunan + bulunamayan)
        sources = []
        for node in reranked_nodes:
            metadata = node.node.metadata or {}
            sources.append({
                "file": metadata.get("file_name", "unknown"),
                "page": metadata.get("source", metadata.get("page_label", "unknown")),
                "snippet": node.node.text[:300].strip()
            })

        return gen(), sources

    # -----------------------
    # ASK FUNCTION (Hybrid: RAG → LLM fallback)
    # -----------------------

    # Kullanıcının doğrudan LLM'den cevap istemesini tanıyan anahtar kelimeler
    _FORCE_LLM_KEYWORDS = [
        "llm'den", "llm den", "llm'den cevap", "genel bilginden", "genel bilgine göre",
        "makalelere bakma", "makalelerden değil", "kendi bilginden", "direkt cevap ver"
    ]

    def ask(self, question: str, allowed_files: list = None, chat_history: list = None):

        # 0a. Kullanıcı açıkça LLM'den cevap mı istiyor? (router'dan önce kontrol et)
        question_lower = question.lower()
        force_llm = any(kw in question_lower for kw in self._FORCE_LLM_KEYWORDS)

        if force_llm:
            # Talimat kelimelerini sorudan temizle, saf soruyu çıkar
            clean_question = question
            for kw in self._FORCE_LLM_KEYWORDS:
                clean_question = clean_question.replace(kw, "").replace(kw.capitalize(), "")
            clean_question = clean_question.strip().strip(".?,!")

            llm_stream = self._ask_llm_general(clean_question)
            return {
                "answer_stream": llm_stream,
                "sources": [],
                "source_type": "force_llm",
                "translated_query": "-",
                "best_score": 0.0,
                "route": "FORCE_LLM"
            }

        # 0b. Sohbet Hafızasını Kullanarak Soruyu Bağımsızlaştır
        standalone_question = self._condense_question(question, chat_history)

        # 1. Router ile Rotayı Belirle (CHAT, FAST veya DEEP)
        route = self._route_query(standalone_question)

        if route == "CHAT":
            # Makalelerde arama yapmadan doğrudan sohbet et
            llm_stream = self._ask_llm_directly(question, allowed_files=allowed_files)
            return {
                "answer_stream": llm_stream,
                "sources": [],
                "source_type": "chat",
                "translated_query": "-",
                "best_score": 0.0,
                "route": "CHAT"
            }

        # 2. Query Translation: TR → EN
        en_question = self._translate_to_english(standalone_question)

        # 3. Hızlı alaka kontrolü: Hybrid arama yap (Vector + BM25) her zaman top_k=20 getirir
        nodes = self._retriever.retrieve(en_question)

        # Multi-PDF Filtreleme:
        if allowed_files is not None:
            nodes = [n for n in nodes if n.node.metadata.get("file_name") in allowed_files]

        # Eğer filtreleme sonrası hiç node kalmadıysa direkt LLM'e git
        if not nodes:
            llm_stream = self._ask_llm_directly(question, allowed_files=allowed_files)
            return {
                "answer_stream": llm_stream,
                "sources": [],
                "source_type": "llm",
                "translated_query": en_question,
                "best_score": 0.0,
                "route": route
            }

        # 4. Reranker'ı Çalıştır
        reranked_nodes = self.reranker.postprocess_nodes(
            nodes, query_bundle=QueryBundle(en_question)
        )

        # FAST rotasıysa sadece en iyi 3 sonucu al
        if route != "DEEP":
            reranked_nodes = reranked_nodes[:3]

        best_score = max(
            (n.score for n in reranked_nodes if n.score is not None),
            default=0.0
        )

        # 4a. PDF'de ilgili içerik bulunduysa (Skor eşiği geçildiyse) → RAG cevabı üret
        if best_score >= RELEVANCE_THRESHOLD:

            # DEEP modda: Makale bazlı per-paper sentez
            if route == "DEEP":
                active_pdfs = allowed_files if allowed_files is not None else self._pdf_files
                deep_stream, sources = self._synthesize_per_paper(
                    original_question=standalone_question,
                    reranked_nodes=reranked_nodes,
                    all_pdfs=active_pdfs
                )
                return {
                    "answer_stream": deep_stream,
                    "sources": sources,
                    "source_type": "rag",
                    "translated_query": en_question,
                    "best_score": round(best_score, 3),
                    "route": route
                }

            # FAST modda: Standart synthesizer
            response = self._synthesizer.synthesize(en_question, nodes=reranked_nodes)
            # response is a StreamingResponse object because streaming=True

            # source_meta: generator içinde kaynak tipini güncellemek için mutable dict
            source_meta = {"actual_type": "rag"}

            # RAG cevabının "makalede yok" sinyali verip vermediğini yakalayan anahtar kalıplar
            _NOT_FOUND_SIGNALS = [
                "bu bilgi makalelerde bulunamadı",
                "makalelerde bu konuya özel olarak rastlamadım",
                "genel bilgime göre",
                "makalelerde yer almamaktadır",
                "makalelerde bu konuda bilgi bulunmamaktadır",
            ]
            
            def rag_gen():
                buffer = ""
                # İlk 200 karakteri biriktirip kontrol et
                try:
                    while len(buffer) < 200:
                        chunk = next(response.response_gen)
                        buffer += chunk
                except StopIteration:
                    pass
                
                # Eğer RAG cevabı "yok/genel bilgi" sinyali veriyorsa LLM Fallback'e yönlendir
                buffer_lower = buffer.lower()
                is_not_found = any(signal in buffer_lower for signal in _NOT_FOUND_SIGNALS)
                # Ek kontrol: "bulunamadı" varsa ama "ancak/fakat" yoksa (kısmi bilgi değil, tam yok)
                if not is_not_found:
                    is_not_found = (
                        "bulunamadı" in buffer_lower
                        and "ancak" not in buffer_lower
                        and "fakat" not in buffer_lower
                    )

                if is_not_found:
                    source_meta["actual_type"] = "llm"   # ← gerçek kaynağı işaretle
                    llm_stream = self._ask_llm_directly(question, allowed_files=allowed_files)
                    for text in llm_stream:
                        yield text
                else:
                    yield buffer
                    for text in response.response_gen:
                        yield text

            sources = []
            if hasattr(response, "source_nodes"):
                for node in response.source_nodes:
                    metadata = node.node.metadata or {}
                    sources.append({
                        "file": metadata.get("file_name", "unknown"),
                        "page": metadata.get("source", metadata.get("page_label", "unknown")),
                        "snippet": node.node.text[:300].strip()
                    })

            return {
                "answer_stream": rag_gen(),
                "sources": sources,
                "source_type": "rag",          # başlangıç değeri
                "source_meta": source_meta,    # stream bittikten sonra gerçek tipi buradan oku
                "translated_query": en_question,
                "best_score": round(best_score, 3),
                "route": route
            }

        # 4b. PDF'de yok (Reranker düşük skor verdi) → LLM genel bilgisiyle cevap ver
        else:

            llm_stream = self._ask_llm_directly(question, allowed_files=allowed_files)

            return {
                "answer_stream": llm_stream,
                "sources": [],
                "source_type": "llm",       # LLM'den cevap
                "translated_query": en_question,
                "best_score": round(best_score, 3),
                "route": route
            }