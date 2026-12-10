"""Module 15 RAG exercise CLI using OpenRouter-compatible OpenAI clients.

Example:
    python "15.8 Module 15 Exercises.py" --input-dir ./docs \
        --chunk-strategy recursive --chunk-size 400 --overlap 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


# Consistent with the OpenRouter pattern used in Phases 2 and 3.
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
DEFAULT_EXPANSION_MODEL = "openai/gpt-4o-mini"
BENCHMARK_CHUNK_SIZES = (256, 512, 1024)
WORD_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")
SENTENCE_END_PATTERN = re.compile(r"""[.!?]["'”’)\]]*\s*$""")


@dataclass(frozen=True)
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ChunkQuality:
    score: float
    average_sentence_length: float
    lexical_diversity: float
    truncated_mid_sentence: bool


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    chunk_id: str
    metadata: dict[str, Any]


class ChunkQualityScorer:
    """Score sentence length, lexical diversity, and sentence-boundary completeness."""

    def __init__(self, min_score: float = 0.0) -> None:
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1.")
        self.min_score = min_score

    def score(self, text: str) -> ChunkQuality:
        words = WORD_PATTERN.findall(text.casefold())
        sentences = [
            sentence.strip()
            for sentence in SENTENCE_PATTERN.split(text.strip())
            if sentence.strip()
        ]
        sentence_word_counts = [
            len(WORD_PATTERN.findall(sentence)) for sentence in sentences
        ]
        average_sentence_length = (
            sum(sentence_word_counts) / len(sentence_word_counts)
            if sentence_word_counts
            else 0.0
        )
        lexical_diversity = len(set(words)) / len(words) if words else 0.0
        truncated_mid_sentence = bool(text.strip()) and not bool(
            SENTENCE_END_PATTERN.search(text.strip())
        )

        if average_sentence_length < 8:
            sentence_length_score = average_sentence_length / 8
        elif average_sentence_length <= 25:
            sentence_length_score = 1.0
        else:
            sentence_length_score = max(
                0.0, 1.0 - (average_sentence_length - 25) / 25
            )
        completeness_score = 0.0 if truncated_mid_sentence else 1.0
        quality_score = (
            0.4 * sentence_length_score
            + 0.4 * lexical_diversity
            + 0.2 * completeness_score
        )

        return ChunkQuality(
            score=round(quality_score, 4),
            average_sentence_length=round(average_sentence_length, 2),
            lexical_diversity=round(lexical_diversity, 4),
            truncated_mid_sentence=truncated_mid_sentence,
        )

    def filter_chunks(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        return [chunk for chunk in chunks if self.score(chunk.text).score >= self.min_score]


def _split_span(
    text: str,
    start: int,
    end: int,
    max_chars: int,
    separators: Sequence[str],
) -> list[tuple[int, int]]:
    """Recursively apply preferred boundaries while retaining original offsets."""
    pending = [(start, end)]
    spans: list[tuple[int, int]] = []

    while pending:
        span_start, span_end = pending.pop()
        if span_end - span_start <= max_chars:
            spans.append((span_start, span_end))
            continue

        limit = span_start + max_chars
        min_boundary = span_start + max(1, max_chars // 2)
        split_at: int | None = None
        for separator in separators:
            if not separator:
                continue
            position = text.rfind(separator, min_boundary, limit + len(separator))
            boundary = position + len(separator) if position >= 0 else -1
            if min_boundary < boundary <= limit:
                split_at = boundary
                break

        if split_at is None:
            split_at = limit
        pending.append((split_at, span_end))
        pending.append((span_start, split_at))

    return sorted(spans)


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[Chunk]:
    """Split at paragraph, line, sentence, or word boundaries, then apply overlap."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")
    if not text:
        return []

    core_size = chunk_size - overlap
    spans = _split_span(
        text,
        0,
        len(text),
        core_size,
        ("\n\n", "\n", ". ", "! ", "? ", " "),
    )
    chunks: list[Chunk] = []
    for index, (core_start, core_end) in enumerate(spans):
        start = max(0, core_start - overlap) if index else core_start
        chunks.append(
            Chunk(
                text=text[start:core_end],
                doc_id=doc_id,
                chunk_index=index,
                char_start=start,
                char_end=core_end,
            )
        )
    return chunks


def fixed_char_chunk(
    text: str,
    doc_id: str,
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[Chunk]:
    """Split text into fixed-size character windows with a configurable overlap."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    for index, start in enumerate(range(0, len(text), step)):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(
                text=text[start:end],
                doc_id=doc_id,
                chunk_index=index,
                char_start=start,
                char_end=end,
            )
        )
    return chunks


def read_documents(input_dir: Path) -> dict[str, str]:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    paths = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in {".txt", ".md"}
    )
    documents = {
        path.relative_to(input_dir).as_posix(): path.read_text(encoding="utf-8")
        for path in paths
    }
    if not documents:
        raise ValueError(f"No .txt or .md files found in {input_dir}.")
    return documents


def _openai_client() -> Any:
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OpenRouter support requires the 'openai' and 'python-dotenv' packages."
        ) from exc

    load_dotenv()
    openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY belum disetel di file .env atau environment."
        )
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_api_key,
    )


def _chroma_client(persist_dir: str) -> Any:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB support requires the 'chromadb' package. "
            "Install the Module 11 Vector Databases requirements."
        ) from exc
    return chromadb.PersistentClient(path=persist_dir)


def embed_texts(
    client: Any,
    texts: Sequence[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 100,
) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        response = client.embeddings.create(
            model=model,
            input=list(texts[start : start + batch_size]),
        )
        embeddings.extend(
            item.embedding for item in sorted(response.data, key=lambda item: item.index)
        )
    return embeddings


def chunk_document(
    text: str,
    doc_id: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    if strategy == "fixed":
        return fixed_char_chunk(text, doc_id, chunk_size, overlap)
    if strategy == "recursive":
        return recursive_split(text, doc_id, chunk_size, overlap)
    raise ValueError(f"Unsupported chunk strategy: {strategy}")


def _chunk_id(chunk: Chunk) -> str:
    return f"{chunk.doc_id}::chunk::{chunk.chunk_index}"


def index_documents(
    documents: dict[str, str],
    collection_name: str,
    persist_dir: str,
    chunk_strategy: str,
    chunk_size: int,
    overlap: int,
    min_quality_score: float,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    client: Any | None = None,
) -> tuple[Any, int, int]:
    if client is None:
        client = _openai_client()
    chroma = _chroma_client(persist_dir)
    collection = chroma.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    scorer = ChunkQualityScorer(min_quality_score)

    chunks = [
        chunk
        for doc_id, text in documents.items()
        for chunk in chunk_document(text, doc_id, chunk_strategy, chunk_size, overlap)
    ]
    filtered_chunks = scorer.filter_chunks(chunks)
    embeddings = embed_texts(client, [chunk.text for chunk in filtered_chunks], embedding_model)

    for doc_id in documents:
        previous = collection.get(where={"doc_id": doc_id})
        if previous["ids"]:
            collection.delete(ids=previous["ids"])

    batch_size = 100
    for start in range(0, len(filtered_chunks), batch_size):
        batch = filtered_chunks[start : start + batch_size]
        collection.add(
            ids=[_chunk_id(chunk) for chunk in batch],
            documents=[chunk.text for chunk in batch],
            embeddings=embeddings[start : start + batch_size],
            metadatas=[
                {
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "quality_score": scorer.score(chunk.text).score,
                }
                for chunk in batch
            ],
        )
    return collection, len(chunks), len(filtered_chunks)


def expand_query(
    client: Any,
    query: str,
    model: str = DEFAULT_EXPANSION_MODEL,
) -> list[str]:
    """Ask an LLM for three meaning-preserving, semantically varied paraphrases."""
    response = client.chat.completions.create(
        model=model,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Generate exactly three distinct semantic paraphrases of the "
                    "user's search query. Preserve its intent and return JSON as "
                    '{"queries": ["...", "...", "..."]}.'
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The query-expansion model returned an empty response.")
    parsed = json.loads(content)
    queries = parsed.get("queries") if isinstance(parsed, dict) else None
    if (
        not isinstance(queries, list)
        or len(queries) != 3
        or any(not isinstance(item, str) or not item.strip() for item in queries)
    ):
        raise ValueError(
            "The query-expansion model must return exactly three non-empty queries."
        )
    unique_queries = list(dict.fromkeys(item.strip() for item in queries))
    if len(unique_queries) != 3:
        raise ValueError("The query-expansion model returned duplicate paraphrases.")
    return unique_queries


class RAGRetriever:
    """Retrieve chunks from Chroma, optionally fusing four query rankings with RRF."""

    def __init__(
        self,
        collection: Any,
        client: Any,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        expansion_model: str = DEFAULT_EXPANSION_MODEL,
        rrf_constant: int = 60,
    ) -> None:
        if rrf_constant < 1:
            raise ValueError("rrf_constant must be greater than zero.")
        self._collection = collection
        self._client = client
        self._embedding_model = embedding_model
        self._expansion_model = expansion_model
        self._rrf_constant = rrf_constant

    def retrieve(
        self,
        query: str,
        k: int = 3,
        query_expansion: bool = False,
    ) -> list[RetrievedChunk]:
        if k < 1:
            raise ValueError("k must be greater than zero.")
        count = self._collection.count()
        if count == 0:
            return []

        queries = [query]
        if query_expansion:
            queries.extend(expand_query(self._client, query, self._expansion_model))
        query_embeddings = embed_texts(
            self._client, queries, model=self._embedding_model
        )
        results = self._collection.query(
            query_embeddings=query_embeddings,
            n_results=min(k, count),
            include=["documents", "metadatas"],
        )

        fused_scores: dict[str, float] = {}
        chunk_data: dict[str, RetrievedChunk] = {}
        for result_index, ids in enumerate(results["ids"]):
            documents = results["documents"][result_index]
            metadatas = results["metadatas"][result_index]
            for rank, (chunk_id, text, metadata) in enumerate(
                zip(ids, documents, metadatas), start=1
            ):
                meta = metadata or {}
                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                    1.0 / (self._rrf_constant + rank)
                )
                chunk_data[chunk_id] = RetrievedChunk(
                    text=text,
                    doc_id=str(meta.get("doc_id", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=0.0,
                    chunk_id=chunk_id,
                    metadata=meta,
                )

        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: fused_scores[chunk_id],
            reverse=True,
        )[:k]
        return [
            RetrievedChunk(
                text=chunk_data[chunk_id].text,
                doc_id=chunk_data[chunk_id].doc_id,
                chunk_index=chunk_data[chunk_id].chunk_index,
                score=round(fused_scores[chunk_id], 6),
                chunk_id=chunk_id,
                metadata=chunk_data[chunk_id].metadata,
            )
            for chunk_id in ranked_ids
        ]


def precision_at_k(
    retrieved: Sequence[RetrievedChunk],
    relevant_doc_ids: Sequence[str],
    k: int = 3,
) -> float:
    if k < 1:
        raise ValueError("k must be greater than zero.")
    relevant = set(relevant_doc_ids)
    hits = sum(
        1 for chunk in retrieved[:k] if chunk.doc_id in relevant
    )
    return hits / k


def load_qa_labels(qa_file: Path, document_ids: set[str]) -> list[dict[str, Any]]:
    try:
        labels = json.loads(qa_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in benchmark label file {qa_file}: {exc}") from exc
    if not isinstance(labels, list) or len(labels) != 10:
        raise ValueError("The benchmark label file must contain exactly 10 QA entries.")

    for index, label in enumerate(labels, start=1):
        if not isinstance(label, dict):
            raise ValueError(f"QA entry {index} must be a JSON object.")
        if not isinstance(label.get("question"), str) or not label["question"].strip():
            raise ValueError(f"QA entry {index} needs a non-empty 'question'.")
        if not isinstance(label.get("answer"), str) or not label["answer"].strip():
            raise ValueError(f"QA entry {index} needs a non-empty labeled 'answer'.")
        relevant_ids = label.get("relevant_doc_ids")
        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
            or any(not isinstance(doc_id, str) for doc_id in relevant_ids)
        ):
            raise ValueError(
                f"QA entry {index} needs non-empty 'relevant_doc_ids' paths."
            )
        unknown_ids = set(relevant_ids) - document_ids
        if unknown_ids:
            raise ValueError(
                f"QA entry {index} references unknown documents: "
                + ", ".join(sorted(unknown_ids))
            )
    return labels


def benchmark_chunk_sizes(
    documents: dict[str, str],
    labels: Sequence[dict[str, Any]],
    collection_prefix: str,
    persist_dir: str,
    chunk_strategy: str,
    overlap: int,
    min_quality_score: float,
    embedding_model: str,
    client: Any,
) -> dict[str, Any]:
    if len(documents) != 5:
        raise ValueError(
            f"The chunk-size benchmark requires exactly 5 documents; found {len(documents)}."
        )
    results: dict[str, Any] = {}
    for chunk_size in BENCHMARK_CHUNK_SIZES:
        collection_name = f"{collection_prefix}_{chunk_size}"
        collection, total_chunks, indexed_chunks = index_documents(
            documents=documents,
            collection_name=collection_name,
            persist_dir=persist_dir,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            overlap=overlap,
            min_quality_score=min_quality_score,
            embedding_model=embedding_model,
            client=client,
        )
        retriever = RAGRetriever(collection, client, embedding_model=embedding_model)
        per_question = []
        for label in labels:
            retrieved = retriever.retrieve(label["question"], k=3)
            per_question.append(
                {
                    "question": label["question"],
                    "precision_at_3": precision_at_k(
                        retrieved, label["relevant_doc_ids"], k=3
                    ),
                }
            )
        mean_precision = sum(
            item["precision_at_3"] for item in per_question
        ) / len(per_question)
        results[str(chunk_size)] = {
            "collection": collection_name,
            "total_chunks_before_filter": total_chunks,
            "indexed_chunks": indexed_chunks,
            "mean_precision_at_3": round(mean_precision, 4),
            "questions": per_question,
        }
    return results


def _valid_collection_name(name: str) -> str:
    if (
        not 3 <= len(name) <= 63
        or not name[0].isalnum()
        or not name[-1].isalnum()
        or any(not (char.islower() or char.isdigit() or char in "._-") for char in name)
        or ".." in name
    ):
        raise argparse.ArgumentTypeError(
            "collection names must be 3-63 characters, start/end with a letter "
            "or digit, and contain only lowercase letters, digits, '.', '_' or '-'."
        )
    return name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest and retrieve documents with ChromaDB for Module 15."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--chunk-strategy", choices=("recursive", "fixed"), default="recursive"
    )
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument(
        "--collection-name", type=_valid_collection_name, default="module15_documents"
    )
    parser.add_argument("--persist-dir", default="./chroma_db")
    parser.add_argument("--min-quality-score", type=float, default=0.0)
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="OpenRouter embedding model (default: OPENROUTER_EMBEDDING_MODEL or nvidia/nemotron-3.5-embed-1b:free).",
    )
    parser.add_argument(
        "--expansion-model",
        default=None,
        help="OpenRouter chat model (default: OPENROUTER_CHAT_MODEL or openai/gpt-4o-mini).",
    )

    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--query", help="Retrieve chunks for this query.")
    operation.add_argument(
        "--benchmark-qa",
        type=Path,
        help="Benchmark 256/512/1024 character chunks using a labeled QA JSON file.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--query-expansion",
        action="store_true",
        help="Generate three query paraphrases and fuse four rankings with RRF.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        parser.error("--chunk-size must be greater than zero.")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--overlap must be at least zero and smaller than --chunk-size.")
    if not 0.0 <= args.min_quality_score <= 1.0:
        parser.error("--min-quality-score must be between 0 and 1.")
    if args.top_k < 1:
        parser.error("--top-k must be greater than zero.")
    if args.query_expansion and not args.query:
        parser.error("--query-expansion can only be used with --query.")

    try:
        documents = read_documents(args.input_dir)
        client = _openai_client()
        args.embedding_model = (
            args.embedding_model
            or os.environ.get("OPENROUTER_EMBEDDING_MODEL")
            or DEFAULT_EMBEDDING_MODEL
        )
        args.expansion_model = (
            args.expansion_model
            or os.environ.get("OPENROUTER_CHAT_MODEL")
            or DEFAULT_EXPANSION_MODEL
        )
        if args.benchmark_qa:
            labels = load_qa_labels(args.benchmark_qa, set(documents))
            results = benchmark_chunk_sizes(
                documents=documents,
                labels=labels,
                collection_prefix=args.collection_name,
                persist_dir=args.persist_dir,
                chunk_strategy=args.chunk_strategy,
                overlap=args.overlap,
                min_quality_score=args.min_quality_score,
                embedding_model=args.embedding_model,
                client=client,
            )
            print(json.dumps(results, indent=2, ensure_ascii=False))
            return 0

        if args.query:
            chroma = _chroma_client(args.persist_dir)
            collection = chroma.get_collection(name=args.collection_name)
            retriever = RAGRetriever(
                collection,
                client,
                embedding_model=args.embedding_model,
                expansion_model=args.expansion_model,
            )
            retrieved = retriever.retrieve(
                args.query, k=args.top_k, query_expansion=args.query_expansion
            )
            print(
                json.dumps(
                    [asdict(chunk) for chunk in retrieved],
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0

        collection, total_chunks, indexed_chunks = index_documents(
            documents=documents,
            collection_name=args.collection_name,
            persist_dir=args.persist_dir,
            chunk_strategy=args.chunk_strategy,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            min_quality_score=args.min_quality_score,
            embedding_model=args.embedding_model,
            client=client,
        )
        print(
            f"Ingested {len(documents)} documents into {args.collection_name!r}: "
            f"{indexed_chunks}/{total_chunks} chunks passed quality filtering. "
            f"Collection now contains {collection.count()} chunks."
        )
        return 0
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())