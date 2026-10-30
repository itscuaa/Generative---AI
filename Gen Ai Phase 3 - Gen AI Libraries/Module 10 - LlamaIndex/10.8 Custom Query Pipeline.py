import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.response_synthesizers import (
    get_response_synthesizer,
    ResponseMode,
)
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Load .env dari folder utama Gen Ai
load_dotenv(r"D:\Tugas\Semester 7\Gen Ai\.env")

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY tidak ditemukan di file .env"
    )

# Konfigurasi LLM OpenRouter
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

# Embedding lokal, tanpa API OpenAI
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = [
    Document(
        text="HNSW (Hierarchical Navigable Small World) is the graph algorithm powering most modern vector search."
    ),
    Document(
        text="IVF (Inverted File Index) partitions vectors into clusters for fast approximate search."
    ),
    Document(
        text="PQ (Product Quantisation) compresses vectors to reduce memory usage at the cost of recall."
    ),
    Document(
        text="Exact nearest-neighbour search guarantees correctness but is O(n) - unusable at scale."
    ),
]

index = VectorStoreIndex.from_documents(documents)

retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=2,
)

# Different response modes
for mode in [
    ResponseMode.COMPACT,
    ResponseMode.TREE_SUMMARIZE,
]:
    synthesiser = get_response_synthesizer(
        response_mode=mode
    )

    engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesiser,
    )

    response = engine.query(
        "What algorithms are used in vector search?"
    )

    print(f"[{mode}] {str(response)[:120]}\n")
