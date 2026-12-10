import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    resp = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


class VectorMemory:
    """
    Stores all conversation turns as embeddings.
    At query time, retrieves only the most semantically relevant past turns.
    Scales to thousands of turns without cost proportional to history length.
    """

    def __init__(
        self,
        session_id: str,
        persist_dir: str | None = None,
    ):
        self.session_id = session_id
        target_dir = persist_dir or str(Path(tempfile.gettempdir()) / "vector_memory")
        chroma = chromadb.PersistentClient(path=target_dir)
        self._collection = chroma.get_or_create_collection(
            name=f"memory_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(self, role: str, content: str) -> None:
        """Embed and store a single message turn."""
        embedding = embed([content])[0]
        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[
                {
                    "role": role,
                    "session": self.session_id,
                    "timestamp": time.time(),
                }
            ],
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: Optional[str] = None,
    ) -> list[dict]:
        """Return the k most relevant past turns for a query."""
        n = min(k, self._collection.count())
        if n == 0:
            return []
        q_embedding = embed([query])[0]
        where = {"role": {"$eq": role_filter}} if role_filter else None
        kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)
        return [
            {
                "content": doc,
                "role": meta["role"],
                "timestamp": meta["timestamp"],
                "relevance": round(1 - dist / 2, 4),
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def get_relevant_context(self, current_query: str, k: int = 4) -> str:
        """Format recalled memories as a context string for the LLM."""
        memories = self.recall(current_query, k=k)
        if not memories:
            return ""
        # Sort by timestamp to restore chronological order
        memories.sort(key=lambda m: m["timestamp"])
        lines = ["Relevant conversation history:"]
        for m in memories:
            lines.append(f"{m['role'].upper()}: {m['content'][:120]}")
        return "\n".join(lines)

    @property
    def size(self) -> int:
        return self._collection.count()


if __name__ == "__main__":
    test_dir = str(Path(tempfile.gettempdir()) / "vec_memory_test")
    vm = VectorMemory("session_test_001", persist_dir=test_dir)
    turns = [
        ("user", "I'm building a RAG system. What vector database should I use?"),
        ("assistant", "For development, start with ChromaDB. For production, consider Pinecone or Weaviate."),
        ("user", "What embedding model do you recommend?"),
        ("assistant", "text-embedding-3-small from OpenAI is a great balance of quality and cost."),
        ("user", "How should I chunk my documents?"),
        ("assistant", "Use RecursiveCharacterTextSplitter with chunk_size=512 and overlap=64 for most cases."),
        ("user", "What LLM should I use for generation?"),
        ("assistant", "Claude Sonnet 4.5 or GPT-4o are both excellent for RAG generation tasks."),
        ("user", "I'm worried about hallucination."),
        ("assistant", "Add a faithfulness score check after generation using LLM-as-judge."),
    ]
    for role, content in turns:
        vm.add_turn(role, content)

    print(f"Stored {vm.size} turns\n")
    new_query = "Remind me what you said about vector databases?"
    context = vm.get_relevant_context(new_query, k=3)
    print(context)
    shutil.rmtree(test_dir, ignore_errors=True)
