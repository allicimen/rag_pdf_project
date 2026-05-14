# -*- coding: utf-8 -*-
import sys
import os

# UTF-8 force et (Windows terminal encoding sorununu aş)
sys.stdout.reconfigure(encoding='utf-8')

os.chdir(r"c:\Users\memet\rag_project")

print("=" * 60)
print("RAG DEBUG TEST v2")
print("=" * 60)

from config import OPENAI_API_KEY
from llama_index.core import StorageContext, load_index_from_storage, Settings, PromptTemplate
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

llm = OpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini")
embed_model = OpenAIEmbedding(api_key=OPENAI_API_KEY, model="text-embedding-3-small")
Settings.llm = llm
Settings.embed_model = embed_model

storage_context = StorageContext.from_defaults(persist_dir=r"c:\Users\memet\rag_project\storage")
index = load_index_from_storage(storage_context)
print("Index yuklendi OK")

# -------------------------------------------------------
# TEST 1: Raw retriever ile node bul
# -------------------------------------------------------
print("\n--- TEST 1: Raw Retriever ---")
retriever = index.as_retriever(similarity_top_k=5)
nodes = retriever.retrieve("What is LSTM long short term memory")
print(f"Bulunan node sayisi: {len(nodes)}")
for i, n in enumerate(nodes):
    score = round(n.score, 4) if n.score else "N/A"
    snippet = n.node.text[:100].encode('ascii', errors='replace').decode('ascii')
    print(f"  Node {i}: score={score} | {snippet}")

# -------------------------------------------------------
# TEST 2: Query engine ile tam sorgu
# -------------------------------------------------------
print("\n--- TEST 2: Query Engine ---")
qe = index.as_query_engine(
    similarity_top_k=5,
    response_mode="compact"
)
response = qe.query("What is LSTM?")
print(f"source_nodes sayisi: {len(response.source_nodes)}")
answer = str(response)
print(f"Cevap (ilk 300 karakter): {answer[:300]}")

# -------------------------------------------------------
# TEST 3: TR soru - tam ask() akışı
# -------------------------------------------------------
print("\n--- TEST 3: ask() fonksiyonu ---")
from rag_engine import RAGEngine
engine = RAGEngine()

result = engine.ask("LSTM ne demek")
print(f"translated_query : {result.get('translated_query', 'YOK')}")
print(f"sources sayisi   : {len(result['sources'])}")
print(f"answer (ilk 300) : {result['answer'][:300]}")

print("\n" + "=" * 60)
print("TAMAMLANDI")
print("=" * 60)
