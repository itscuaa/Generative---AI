import contextlib
import importlib.util
import io
import os
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
openai_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)


def _load_from(filename: str, *names: str):
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return tuple(getattr(module, name) for name in names)


(fixed_char_chunk,) = _load_from("15.2 Strategy 1.py", "fixed_char_chunk")
(recursive_split,) = _load_from("15.2 Strategy 2.py", "recursive_split")
(sentence_chunk,) = _load_from("15.2 Strategy 3.py", "sentence_chunk")
Chunk, RAGIndexer = _load_from("15.3 Embedding and Indexing Pipeline.py", "Chunk", "RAGIndexer")
(RAGRetriever,) = _load_from("15.4 The Retrieval Pipeline.py", "RAGRetriever")
(RAGPromptBuilder,) = _load_from("15.5 Context Injection and Prompt Construction.py", "RAGPromptBuilder")
(retrieve_and_rerank,) = _load_from("15.6 Reranking.py", "retrieve_and_rerank")

class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """
    def __init__(
        self,
        indexer: "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str | None = None,
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate
        selected_model = model or os.environ.get("OPENROUTER_CHAT_MODEL", "openrouter/free")
        response = openai_client.chat.completions.create(
            model=selected_model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {"doc_id": c.doc_id, "chunk_index": c.chunk_index,
                 "text": c.text, "score": c.score}
                for c in chunks
            ],
            "chunks_used": len(chunks),
        }


if __name__ == "__main__":
    import pprint
    import tempfile

    docs = [
        "RAG (Retrieval-Augmented Generation) is a technique that improves LLM responses by retrieving relevant documents at inference time.",
        "The retrieved documents are injected into the context window, allowing the model to generate answers based on the provided information.",
    ]
    doc_ids = ["doc_001", "doc_002"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        indexer = RAGIndexer(collection_name="e2e_rag_demo", persist_dir=tmp_dir)
        retriever = RAGRetriever(indexer._collection)
        pipeline = RAGPipeline(indexer=indexer, retriever=retriever, use_reranking=False, final_k=2)

        pipeline.add_documents(docs, doc_ids)
        result = pipeline.query("What is RAG and how does it work?")

        print("\n=== COMPLETE RAG PIPELINE ===\n")
        print(f"Question: {result['question']}\n")
        print(f"Answer: {result['answer']}\n")
        compact_sources = [{"doc_id": s["doc_id"], "score": s["score"]} for s in result["sources"]]
        print(f"Sources: {pprint.pformat(compact_sources, indent=4)}\n")
        print(f"Chunks Used: {result['chunks_used']}")