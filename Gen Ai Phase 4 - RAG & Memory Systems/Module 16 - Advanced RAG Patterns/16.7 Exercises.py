"""
MODULE 16 - ADVANCED RAG PATTERNS
Gabungan Exercise 16.7 (Exercise 1-4) dalam satu file.

Persiapan:
1. pip install openai python-dotenv chromadb rank-bm25 numpy
2. Buat file .env:
   OPENAI_API_KEY=isi_api_key
3. Buat folder ./docs dan masukkan file .txt / .md.
4. Jalankan:
   python module16_exercises.py

Catatan:
- Evaluasi Precision@3 memakai relevant_terms sebagai label sederhana.
  Untuk penelitian yang lebih valid, ganti dengan relevant_doc_ids hasil
  pelabelan manual.
- Self-query diuji dengan expected_filters yang disediakan.
- API OpenAI digunakan untuk chat dan embedding.
"""

import os
import re
import json
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY belum ditemukan. Tambahkan ke file .env."
    )

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=API_KEY)

CHAT_MODEL = os.getenv("OPENROUTER_CHAT_MODEL", "openrouter/free")
EMBEDDING_MODEL = os.getenv(
    "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
)


def _parse_json_dict(content: str | None) -> dict:
    raw = (content or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}

DOCS_DIR = Path("./docs")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 3
RRF_K = 60

# Five metadata fields used by Self-Query.
METADATA_FIELDS = [
    "category",
    "language",
    "difficulty",
    "year",
    "topic",
]


# ============================================================
# 2. DOCUMENT LOADING AND CHUNKING
# ============================================================

def load_documents(folder: Path) -> list[dict]:
    """Load all .txt and .md files from a folder."""
    if not folder.exists():
        raise FileNotFoundError(
            f"Folder {folder} tidak ditemukan. Buat folder docs terlebih dahulu."
        )

    documents = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                documents.append({
                    "doc_id": path.stem,
                    "source": str(path),
                    "text": text,
                })

    if not documents:
        raise RuntimeError("Tidak ada file .txt atau .md yang berisi teks di folder docs.")

    return documents


def chunk_text(text: str, size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple recursive-style chunking with paragraph/sentence boundaries."""
    if overlap >= size:
        raise ValueError("CHUNK_OVERLAP harus lebih kecil dari CHUNK_SIZE.")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            boundary = max(
                text.rfind("\n\n", start, end),
                text.rfind(". ", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + size // 2:
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks


def infer_metadata(doc_id: str, text: str) -> dict:
    """Basic metadata inference; adjust these rules to match your corpus."""
    lower = (doc_id + " " + text[:1000]).lower()

    category = "article"
    if "tutorial" in lower or "how to" in lower:
        category = "tutorial"
    elif "benchmark" in lower or "evaluation" in lower:
        category = "benchmark"
    elif "research" in lower or "study" in lower:
        category = "research"

    language = "python" if "python" in lower else "general"

    difficulty = "beginner"
    if any(word in lower for word in ["advanced", "complex", "optimization"]):
        difficulty = "advanced"
    elif "intermediate" in lower:
        difficulty = "intermediate"

    year_match = re.search(r"\b(20\d{2})\b", lower)
    year = int(year_match.group(1)) if year_match else 2025

    topic = "RAG" if "rag" in lower or "retrieval" in lower else "general"

    return {
        "category": category,
        "language": language,
        "difficulty": difficulty,
        "year": year,
        "topic": topic,
    }


def build_chunks(documents: list[dict]) -> list[dict]:
    chunks = []
    for doc in documents:
        for index, text in enumerate(chunk_text(doc["text"])):
            chunks.append({
                "chunk_id": f'{doc["doc_id"]}_{index}',
                "doc_id": doc["doc_id"],
                "chunk_index": index,
                "text": text,
                "metadata": infer_metadata(doc["doc_id"], text),
            })
    return chunks


# ============================================================
# 3. EMBEDDINGS AND DENSE RETRIEVAL
# ============================================================

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Create embeddings in batches."""
    vectors = []
    batch_size = 64

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        vectors.extend([item.embedding for item in response.data])

    return vectors


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class RAGCorpus:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.embeddings = np.array(
            embed_texts([chunk["text"] for chunk in chunks]),
            dtype=np.float32,
        )
        tokenized = [self._tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def dense_search(self, query: str, k: int = TOP_K) -> list[dict]:
        query_vector = np.array(embed_texts([query])[0], dtype=np.float32)
        scores = [
            cosine_similarity(query_vector, vector)
            for vector in self.embeddings
        ]
        indices = np.argsort(scores)[::-1][:k]
        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in indices
        ]

    def bm25_search(self, query: str, k: int = TOP_K) -> list[dict]:
        scores = self.bm25.get_scores(self._tokenize(query))
        indices = np.argsort(scores)[::-1][:k]
        return [
            {**self.chunks[i], "score": float(scores[i])}
            for i in indices
        ]

    def filtered_search(self, query: str, filters: dict,
                        k: int = TOP_K) -> list[dict]:
        candidates = [
            (i, chunk) for i, chunk in enumerate(self.chunks)
            if all(chunk["metadata"].get(key) == value
                   for key, value in filters.items())
        ]

        if not candidates:
            return []

        query_vector = np.array(embed_texts([query])[0], dtype=np.float32)
        scored = [
            (i, cosine_similarity(query_vector, self.embeddings[i]), chunk)
            for i, chunk in candidates
        ]
        scored.sort(key=lambda item: item[1], reverse=True)

        return [
            {**chunk, "score": score}
            for _, score, chunk in scored[:k]
        ]


# ============================================================
# 4. EXERCISE 1 - HyDE
# ============================================================

def generate_hypothetical_document(query: str) -> str:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        max_tokens=250,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a short hypothetical passage that would answer "
                    "the user's question. Return only the passage."
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    return response.choices[0].message.content or query


def hyde_search(corpus: RAGCorpus, query: str, k: int = TOP_K) -> list[dict]:
    hypothetical_doc = generate_hypothetical_document(query)
    return corpus.dense_search(hypothetical_doc, k=k)


# Test labels are keyword-based examples. Edit these to match your documents.
HYDE_TEST_QUERIES = [
    {"query": "What is retrieval augmented generation?",
     "relevant_terms": ["retrieval augmented generation", "rag"]},
    {"query": "How does RAG reduce hallucinations?",
     "relevant_terms": ["hallucination", "grounding", "context"]},
    {"query": "What are vector embeddings used for?",
     "relevant_terms": ["embedding", "vector"]},
    {"query": "How does semantic search work?",
     "relevant_terms": ["semantic search", "similarity"]},
    {"query": "What is the purpose of chunking documents?",
     "relevant_terms": ["chunk", "document"]},
    {"query": "How does BM25 retrieve relevant documents?",
     "relevant_terms": ["bm25", "keyword"]},
    {"query": "What is reciprocal rank fusion?",
     "relevant_terms": ["reciprocal rank fusion", "rrf"]},
    {"query": "Why is metadata filtering useful?",
     "relevant_terms": ["metadata", "filter"]},
    {"query": "How can retrieval improve language model answers?",
     "relevant_terms": ["retrieval", "language model"]},
    {"query": "What is the difference between dense and sparse retrieval?",
     "relevant_terms": ["dense", "sparse", "bm25"]},
]


def is_relevant(chunk: dict, relevant_terms: list[str]) -> bool:
    text = chunk["text"].lower()
    return any(term.lower() in text for term in relevant_terms)


def precision_at_k(results: list[dict], relevant_terms: list[str],
                   k: int = TOP_K) -> float:
    if not results:
        return 0.0
    relevant_count = sum(
        1 for item in results[:k] if is_relevant(item, relevant_terms)
    )
    return relevant_count / k


def run_hyde_experiment(corpus: RAGCorpus) -> None:
    print("\n" + "=" * 65)
    print("EXERCISE 1 - HyDE: PRECISION@3")
    print("=" * 65)

    normal_scores = []
    hyde_scores = []

    for index, case in enumerate(HYDE_TEST_QUERIES, 1):
        normal = corpus.dense_search(case["query"], TOP_K)
        hypothetical = hyde_search(corpus, case["query"], TOP_K)

        p_normal = precision_at_k(normal, case["relevant_terms"])
        p_hyde = precision_at_k(hypothetical, case["relevant_terms"])

        normal_scores.append(p_normal)
        hyde_scores.append(p_hyde)

        print(
            f"Query {index:02d} | Without HyDE: {p_normal:.3f} "
            f"| With HyDE: {p_hyde:.3f}"
        )

    mean_normal = float(np.mean(normal_scores))
    mean_hyde = float(np.mean(hyde_scores))

    print("-" * 65)
    print(f"Average Precision@3 without HyDE: {mean_normal:.3f}")
    print(f"Average Precision@3 with HyDE:    {mean_hyde:.3f}")
    print(f"Difference:                       {mean_hyde - mean_normal:+.3f}")

    print("\nQuery types are not automatically classified in this baseline.")
    print("Review the 10 queries and their scores to identify which types benefit most.")


# ============================================================
# 5. EXERCISE 2 - SELF-QUERY
# ============================================================

SELF_QUERY_TESTS = [
    {
        "query": "Find beginner Python tutorials about RAG from 2024",
        "expected": {
            "language": "python", "difficulty": "beginner",
            "topic": "RAG", "year": 2024, "category": "tutorial"
        },
    },
    {
        "query": "Show advanced benchmark articles about retrieval from 2025",
        "expected": {
            "difficulty": "advanced", "category": "benchmark",
            "topic": "RAG", "year": 2025
        },
    },
    {
        "query": "Find Python research papers about embeddings from 2023",
        "expected": {
            "language": "python", "category": "research", "year": 2023
        },
    },
    {
        "query": "Beginner tutorials about vector databases",
        "expected": {"difficulty": "beginner", "category": "tutorial"},
    },
    {
        "query": "Advanced Python articles about semantic search",
        "expected": {"difficulty": "advanced", "language": "python"},
    },
    {
        "query": "Find RAG benchmarks written in Python",
        "expected": {"category": "benchmark", "language": "python", "topic": "RAG"},
    },
    {
        "query": "Research about retrieval published in 2024",
        "expected": {"category": "research", "year": 2024},
    },
    {
        "query": "Beginner Python guide to embeddings",
        "expected": {"difficulty": "beginner", "language": "python"},
    },
    {
        "query": "Advanced RAG evaluation benchmarks from 2025",
        "expected": {"difficulty": "advanced", "category": "benchmark", "year": 2025},
    },
    {
        "query": "Python tutorial for document chunking",
        "expected": {"language": "python", "category": "tutorial"},
    },
    {
        "query": "Research article about vector search from 2023",
        "expected": {"category": "research", "year": 2023},
    },
    {
        "query": "Beginner RAG tutorial published in 2025",
        "expected": {"difficulty": "beginner", "category": "tutorial", "year": 2025},
    },
    {
        "query": "Advanced Python benchmark for embeddings",
        "expected": {"difficulty": "advanced", "language": "python", "category": "benchmark"},
    },
    {
        "query": "Find research about semantic retrieval",
        "expected": {"category": "research"},
    },
    {
        "query": "Python documentation about RAG",
        "expected": {"language": "python", "topic": "RAG"},
    },
]


def parse_self_query(query: str) -> dict:
    schema = {
        "category": ["article", "tutorial", "benchmark", "research"],
        "language": ["python", "general"],
        "difficulty": ["beginner", "intermediate", "advanced"],
        "year": "integer year or null",
        "topic": ["RAG", "general"],
    }

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        max_tokens=1024,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract metadata filters from the user's search query. "
                    "Return JSON with keys semantic_query and filters. "
                    f"Allowed metadata schema: {json.dumps(schema)}. "
                    "Only include filters explicitly supported by the query. "
                    "Use null/omit unknown values. Do not invent filters."
                ),
            },
            {"role": "user", "content": query},
        ],
    )

    data = _parse_json_dict(response.choices[0].message.content)
    filters = data.get("filters", {})
    clean_filters = {}

    for key in METADATA_FIELDS:
        value = filters.get(key)
        if value is not None:
            clean_filters[key] = value

    return {
        "semantic_query": data.get("semantic_query", query),
        "filters": clean_filters,
    }


def run_self_query_experiment() -> None:
    print("\n" + "=" * 65)
    print("EXERCISE 2 - SELF-QUERY: 15 TEST QUERIES")
    print("=" * 65)

    correct = 0

    for index, case in enumerate(SELF_QUERY_TESTS, 1):
        parsed = parse_self_query(case["query"])
        actual = parsed["filters"]
        expected = case["expected"]

        # A case is correct when all expected key/value pairs are extracted.
        is_correct = all(actual.get(k) == v for k, v in expected.items())
        correct += int(is_correct)

        print(f"\nQuery {index:02d}: {case['query']}")
        print("Semantic query:", parsed["semantic_query"])
        print("Extracted filters:", json.dumps(actual, ensure_ascii=False))
        print("Expected filters:", json.dumps(expected, ensure_ascii=False))
        print("Status:", "CORRECT" if is_correct else "CHECK")

    accuracy = correct / len(SELF_QUERY_TESTS)
    print("\n" + "-" * 65)
    print(f"Correct: {correct}/{len(SELF_QUERY_TESTS)}")
    print(f"Filter extraction accuracy: {accuracy:.2%}")
    print("Note: review CHECK cases manually; expected labels may need adjustment.")


# ============================================================
# 6. EXERCISE 3 - RRF: BM25 + DENSE + HyDE
# ============================================================

def reciprocal_rank_fusion(result_lists: list[list[dict]],
                           k: int = RRF_K) -> list[dict]:
    scores = {}
    lookup = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            chunk_id = item["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            lookup[chunk_id] = item

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [
        {**lookup[chunk_id], "rrf_score": scores[chunk_id]}
        for chunk_id in ranked_ids
    ]


RRF_TEST_QUERIES = HYDE_TEST_QUERIES[:10]


def run_rrf_experiment(corpus: RAGCorpus) -> None:
    print("\n" + "=" * 65)
    print("EXERCISE 3 - RRF: BM25 + DENSE + HyDE")
    print("=" * 65)

    method_scores = {
        "BM25": [],
        "Dense": [],
        "HyDE": [],
        "RRF Combined": [],
    }

    for index, case in enumerate(RRF_TEST_QUERIES, 1):
        bm25_results = corpus.bm25_search(case["query"], TOP_K)
        dense_results = corpus.dense_search(case["query"], TOP_K)
        hyde_results = hyde_search(corpus, case["query"], TOP_K)

        fused = reciprocal_rank_fusion(
            [bm25_results, dense_results, hyde_results]
        )[:TOP_K]

        method_scores["BM25"].append(
            precision_at_k(bm25_results, case["relevant_terms"])
        )
        method_scores["Dense"].append(
            precision_at_k(dense_results, case["relevant_terms"])
        )
        method_scores["HyDE"].append(
            precision_at_k(hyde_results, case["relevant_terms"])
        )
        method_scores["RRF Combined"].append(
            precision_at_k(fused, case["relevant_terms"])
        )

        print(
            f"Query {index:02d} | BM25 {method_scores['BM25'][-1]:.3f} "
            f"| Dense {method_scores['Dense'][-1]:.3f} "
            f"| HyDE {method_scores['HyDE'][-1]:.3f} "
            f"| RRF {method_scores['RRF Combined'][-1]:.3f}"
        )

    print("\nAverage Precision@3")
    print("-" * 45)
    for method, scores in method_scores.items():
        print(f"{method:<18}: {np.mean(scores):.3f}")


# ============================================================
# 7. EXERCISE 4 - RAG EVALUATION DASHBOARD
# ============================================================

EVAL_TEST_CASES = [
    {
        "question": "What is RAG?",
        "ground_truth": "RAG combines information retrieval with language generation.",
    },
    {
        "question": "How does RAG reduce hallucinations?",
        "ground_truth": "RAG retrieves relevant external information to ground model answers.",
    },
    {
        "question": "What are text embeddings?",
        "ground_truth": "Text embeddings represent text as numerical vectors.",
    },
    {
        "question": "What is semantic search?",
        "ground_truth": "Semantic search retrieves content based on meaning and similarity.",
    },
    {
        "question": "Why do we chunk documents?",
        "ground_truth": "Chunking splits long documents into smaller pieces for retrieval.",
    },
    {
        "question": "What is BM25?",
        "ground_truth": "BM25 is a keyword-based ranking algorithm.",
    },
    {
        "question": "What is reciprocal rank fusion?",
        "ground_truth": "RRF combines ranked lists using reciprocal rank scores.",
    },
    {
        "question": "Why use metadata filtering?",
        "ground_truth": "Metadata filtering narrows retrieval using document attributes.",
    },
    {
        "question": "What is dense retrieval?",
        "ground_truth": "Dense retrieval uses vector embeddings to find semantically similar content.",
    },
    {
        "question": "What is sparse retrieval?",
        "ground_truth": "Sparse retrieval uses lexical or keyword matching.",
    },
    {
        "question": "What is HyDE?",
        "ground_truth": "HyDE generates a hypothetical document and uses it for retrieval.",
    },
    {
        "question": "What is a vector database?",
        "ground_truth": "A vector database stores and searches vector embeddings.",
    },
    {
        "question": "What is a retrieval precision metric?",
        "ground_truth": "Precision measures the fraction of retrieved results that are relevant.",
    },
    {
        "question": "What is context recall?",
        "ground_truth": "Context recall measures whether retrieved context contains ground truth information.",
    },
    {
        "question": "What is faithfulness in RAG evaluation?",
        "ground_truth": "Faithfulness measures whether an answer is supported by retrieved context.",
    },
    {
        "question": "What is answer relevance?",
        "ground_truth": "Answer relevance measures whether the answer addresses the question.",
    },
    {
        "question": "What is query expansion?",
        "ground_truth": "Query expansion creates alternative queries to improve retrieval coverage.",
    },
    {
        "question": "What is a reranker?",
        "ground_truth": "A reranker reorders retrieved documents by relevance.",
    },
    {
        "question": "What is document ingestion?",
        "ground_truth": "Document ingestion loads and prepares documents for indexing.",
    },
    {
        "question": "Why evaluate a RAG pipeline?",
        "ground_truth": "Evaluation measures retrieval and answer quality.",
    },
]


def llm_score(system_prompt: str, user_prompt: str) -> float:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    data = _parse_json_dict(response.choices[0].message.content)
    score = float(data.get("score", 0.0))
    return max(0.0, min(1.0, score))


def evaluate_one_case(corpus: RAGCorpus, case: dict) -> dict:
    retrieved = corpus.dense_search(case["question"], TOP_K)
    context = "\n\n".join(item["text"] for item in retrieved)

    if not context:
        context = "No relevant context retrieved."

    answer_response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        max_tokens=250,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using only the supplied context. "
                    "If the context is insufficient, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{case['question']}",
            },
        ],
    )
    answer = answer_response.choices[0].message.content or ""

    faithfulness = llm_score(
        "Score whether every claim in the answer is supported by the context. "
        'Return JSON: {"score": 0.0}.',
        f"Context:\n{context}\n\nAnswer:\n{answer}",
    )

    relevance = llm_score(
        "Score how well the answer addresses the question. "
        'Return JSON: {"score": 0.0}.',
        f"Question:\n{case['question']}\n\nAnswer:\n{answer}",
    )

    recall = llm_score(
        "Score how much of the ground truth information is present in the context. "
        'Return JSON: {"score": 0.0}.',
        f"Ground truth:\n{case['ground_truth']}\n\nContext:\n{context}",
    )

    return {
        "question": case["question"],
        "answer": answer,
        "faithfulness": faithfulness,
        "answer_relevance": relevance,
        "context_recall": recall,
    }


def run_eval_dashboard(corpus: RAGCorpus) -> None:
    print("\n" + "=" * 75)
    print("EXERCISE 4 - RAG EVALUATION DASHBOARD (20 TEST CASES)")
    print("=" * 75)

    results = []

    for index, case in enumerate(EVAL_TEST_CASES, 1):
        print(f"Evaluating {index}/{len(EVAL_TEST_CASES)}: {case['question']}")
        result = evaluate_one_case(corpus, case)
        results.append(result)

    output_file = "rag_eval_results.csv"
    with open(output_file, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question", "answer", "faithfulness",
                "answer_relevance", "context_recall",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nPER-QUESTION SCORES")
    print("-" * 75)
    print(f"{'No.':<5}{'Faithfulness':>15}{'Relevance':>15}{'Context Recall':>18}")
    print("-" * 75)

    for index, result in enumerate(results, 1):
        print(
            f"{index:<5}"
            f"{result['faithfulness']:>15.3f}"
            f"{result['answer_relevance']:>15.3f}"
            f"{result['context_recall']:>18.3f}"
        )

    print("\nAGGREGATE STATISTICS")
    print("-" * 55)
    print(f"{'Metric':<22}{'Mean':>10}{'Min':>10}{'Max':>10}")
    print("-" * 55)

    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [result[metric] for result in results]
        print(
            f"{metric:<22}"
            f"{np.mean(scores):>10.3f}"
            f"{np.min(scores):>10.3f}"
            f"{np.max(scores):>10.3f}"
        )

    print("-" * 55)
    print(f"Total evaluated: {len(results)} questions")
    print(f"CSV saved: {output_file}")


# ============================================================
# 8. MAIN - RUN ALL FOUR EXERCISES
# ============================================================

def main():
    print("=" * 65)
    print("MODULE 16 - ADVANCED RAG PATTERNS")
    print("Combined Exercises 1, 2, 3, and 4")
    print("=" * 65)

    documents = load_documents(DOCS_DIR)
    print(f"\nLoaded documents: {len(documents)}")

    chunks = build_chunks(documents)
    print(f"Created chunks: {len(chunks)}")

    if not chunks:
        raise RuntimeError("Tidak ada chunk yang dapat diproses.")

    print("\nCreating embeddings and BM25 index...")
    corpus = RAGCorpus(chunks)
    print("Corpus indexing completed.")

    # Exercise 1
    run_hyde_experiment(corpus)

    # Exercise 2
    run_self_query_experiment()

    # Exercise 3
    run_rrf_experiment(corpus)

    # Exercise 4
    run_eval_dashboard(corpus)

    print("\n" + "=" * 65)
    print("ALL MODULE 16 EXERCISES COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
