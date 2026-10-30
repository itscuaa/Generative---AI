from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

if not openrouter_api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY belum disetel di file .env."
    )

openrouter_model = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
)

# Configure OpenRouter LLM
Settings.llm = OpenAILike(
    model=openrouter_model,
    api_base="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
    is_chat_model=True,
    context_window=32768,
)

# Configure local Hugging Face embeddings
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Documents
documents = [
    Document(
        text="ChromaDB is an open-source embedding database with a simple Python API.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Pinecone is a managed vector database designed for production workloads.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="FAISS is a library by Meta for efficient similarity search on dense vectors.",
        metadata={"tag": "vector-search"},
    ),
    Document(
        text="pgvector adds vector similarity search to PostgreSQL.",
        metadata={"tag": "vector-db"},
    ),
    Document(
        text="Weaviate is an open-source vector database with a GraphQL API.",
        metadata={"tag": "vector-db"},
    ),
]

# Build vector index
index = VectorStoreIndex.from_documents(documents)

# Create standalone retriever
retriever = VectorIndexRetriever(
    index=index,
    similarity_top_k=3,
)

# Retrieve without synthesising an answer
if __name__ == "__main__":
    nodes = retriever.retrieve("open source vector databases")

    print("Retrieved nodes:")

    for node in nodes:
        print(f" [{node.score:.4f}] {node.text}")
        print(f"  tag: {node.metadata.get('tag')}")
