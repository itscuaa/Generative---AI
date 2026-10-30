from pathlib import Path
import os
from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    Document,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Load file .env dari folder utama Gen Ai
load_dotenv(r"D:\Tugas\Semester 7\Gen Ai\.env")

# Ambil API key OpenRouter
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY tidak ditemukan. Periksa file .env."
    )

# Konfigurasi LLM menggunakan OpenRouter
Settings.llm = OpenAILike(
    model=os.getenv(
        "OPENROUTER_MODEL",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
    ),
    api_base="https://openrouter.ai/api/v1",
    api_key=api_key,
    is_chat_model=True,
    context_window=32768,
)

# Embedding lokal menggunakan Hugging Face
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Folder penyimpanan index di dalam folder modul ini
PERSIST_DIR = str(Path(__file__).parent / "llama_index_store")

documents = [
    Document(
        text="LlamaIndex persists indexes to disk as JSON files."
    ),
    Document(
        text="Loading a persisted index avoids re-embedding on every run."
    ),
]

if __name__ == "__main__":
    # Build and save index
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Index saved to {PERSIST_DIR}")

    # Load index back
    storage_context = StorageContext.from_defaults(
        persist_dir=PERSIST_DIR
    )
    loaded_index = load_index_from_storage(storage_context)

    query_engine = loaded_index.as_query_engine()
    response = query_engine.query(
        "How does LlamaIndex handle persistence?"
    )

    print("After reload:", response)
