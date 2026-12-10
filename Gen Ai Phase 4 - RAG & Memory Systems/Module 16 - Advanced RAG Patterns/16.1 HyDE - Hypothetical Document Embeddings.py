import os
from dataclasses import dataclass

from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

# Konsisten dengan pola OpenRouter di Phase 2 dan Phase 3.
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openrouter/free"
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"


def embed_texts(
    texts: list[str],
    model: str | None = None,
) -> list[list[float]]:
    """Embed texts with the same OpenRouter client used by Module 16."""
    response = openrouter_client.embeddings.create(
        model=model or os.environ.get("OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda result: result.index)
    ]


def generate_hypothetical_document(
    query: str,
    model: str | None = None,
) -> str:
    """
    Ask the LLM via OpenRouter to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL),
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": """Write a short, factual passage (3-5 sentences) that would directly answer
the given question. Write as if you are the ideal document that should be retrieved.
Be specific and informative. Do not say 'this passage' - just write the content.""",
            },
            {"role": "user", "content": f"Question: {query}"},
        ],
    )
    return response.choices[0].message.content


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis: {hypothesis[:100]}...")

    # Embed hypothesis for retrieval
    h_embedding = embed_texts([hypothesis])[0]
    q_embedding = embed_texts([query])[0]

    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding],
        n_results=k,
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4),
                metadata=meta,
            ))

    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding],
            n_results=k,
            include=["documents", "distances", "metadatas"],
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta,
                ))

    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]


if __name__ == "__main__":
    import tempfile
    import chromadb

    class _SimpleRetriever:
        def __init__(self, collection):
            self._collection = collection

    docs = [
        ("doc_001", 0, "RAG is a powerful technique for grounding LLM answers by retrieving relevant documents."),
        ("doc_001", 1, "The model generates an answer from the context provided in the prompt."),
        ("doc_002", 2, "Retrieved documents provide additional context that reduces hallucination in LLMs."),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        chroma = chromadb.PersistentClient(path=tmp_dir)
        collection = chroma.get_or_create_collection(
            name="hyde_demo",
            metadata={"hnsw:space": "cosine"},
        )
        embeddings = embed_texts([text for _, _, text in docs])
        collection.add(
            ids=[f"{doc_id}_{idx}" for doc_id, idx, _ in docs],
            documents=[text for _, _, text in docs],
            embeddings=embeddings,
            metadatas=[{"doc_id": doc_id, "chunk_index": idx} for doc_id, idx, _ in docs],
        )

        retriever = _SimpleRetriever(collection)
        query = "How does RAG reduce hallucination?"
        results = hyde_retrieve(query, retriever, k=3, use_both=True)

        print()
        for chunk in results:
            print(f"Chunk Index: {chunk.chunk_index}")
            print(f"Document ID: {chunk.doc_id}")
            print(f"Similarity: {chunk.score}")
            print(f"Text: {chunk.text[:55]}...\n")


