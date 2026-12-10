from dataclasses import dataclass
import importlib.util
from pathlib import Path


def _load_from_15_3(*names: str):
    path = Path(__file__).resolve().parent / "15.3 Embedding and Indexing Pipeline.py"
    spec = importlib.util.spec_from_file_location("rag_15_3", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(getattr(module, name) for name in names)


embed_texts, Chunk, RAGIndexer = _load_from_15_3("embed_texts", "Chunk", "RAGIndexer")


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """
    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, self._collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)


if __name__ == "__main__":
    import tempfile

    sample_chunks = [
        Chunk(
            text="RAG is a powerful technique for grounding LLM answers. It retrieves documents at inference time.",
            doc_id="rag_intro",
            chunk_index=0,
            char_start=0,
            char_end=97,
        ),
        Chunk(
            text="Those documents are injected into the context window. The model generates an answer from the context.",
            doc_id="rag_intro",
            chunk_index=1,
            char_start=98,
            char_end=199,
        ),
        Chunk(
            text="This avoids hallucination on factual questions. It also allows the model to answer about recent events or private data it was not trained on.",
            doc_id="rag_intro",
            chunk_index=2,
            char_start=200,
            char_end=341,
        ),
    ]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        indexer = RAGIndexer(collection_name="retrieval_demo", persist_dir=tmp_dir)
        indexer.index_chunks(sample_chunks)

        retriever = RAGRetriever(indexer._collection)
        query = "How does RAG ground LLM answers?"
        results = retriever.retrieve(query, k=3)

        print("\n=== RAG Retrieval Results ===\n")
        for chunk in results:
            print(f"Chunk Index : {chunk.chunk_index}")
            print(f"Document ID : {chunk.doc_id}")
            print(f"Similarity  : {chunk.score}")
            print(f"Text        : {chunk.text[:55]}...\n")