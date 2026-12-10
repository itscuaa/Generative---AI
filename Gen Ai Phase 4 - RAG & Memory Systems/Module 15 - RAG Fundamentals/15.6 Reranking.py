from dataclasses import dataclass
import os
from openai import OpenAI
from dotenv import load_dotenv


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict

load_dotenv()
openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

def llm_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """
    Use an LLM to score each candidate chunk's relevance to the query.
    More accurate than embedding similarity but ~5-10x more expensive.
    Use for top-k=20 -> rerank -> return top-3.
    """
    if not chunks:
        return []

    # Format candidates for scoring
    candidate_texts = "\n\n".join(
        f"[Candidate {i+1}]\n{chunk.text}"
        for i, chunk in enumerate(chunks)
    )

    prompt = f"""Score each candidate's relevance to the query on a scale of 0-10.
Return ONLY a JSON array of integers, one per candidate, in order.

Query: {query}

Candidates:
{candidate_texts}

Return format: [score1, score2, ...]"""

    response = client.chat.completions.create(
        model=os.environ.get("OPENROUTER_CHAT_MODEL", "openrouter/free"),
        max_tokens=1024,
        temperature=0,
        messages=[
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ],
    )

    import json, re
    try:
        content = (response.choices[0].message.content or "").strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.DOTALL).strip()
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"\[[\d\s.,]+\]", content)
            if not match:
                raise
            raw = json.loads(match.group(0))
        # Handle both {"scores": [...]} and [...] formats
        scores = raw if isinstance(raw, list) else list(raw.values())[0]
        scores = [float(s) for s in scores]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, IndexError):
        # Fall back to original order if parsing fails
        return chunks[:top_k]

    # Apply LLM scores and sort
    scored = [
        (chunk, llm_score)
        for chunk, llm_score in zip(chunks, scores)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Return top_k chunks with updated scores
    reranked = []
    for chunk, llm_score in scored[:top_k]:
        chunk.score = llm_score / 10.0  # normalise to [0, 1]
        reranked.append(chunk)
    return reranked

# Retrieval pipeline with reranking
def retrieve_and_rerank(
    query: str,
    retriever: "RAGRetriever",
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:
    """Two-stage retrieval: fetch more than needed, then rerank."""
    candidates = retriever.retrieve(query, k=first_pass_k)
    if len(candidates) <= final_k:
        return candidates
    return llm_rerank(query, candidates, top_k=final_k)


if __name__ == "__main__":
    sample_chunks = [
        RetrievedChunk("RAG is a powerful technique for grounding LLM answers.", "rag_intro", 0, 0.75, {}),
        RetrievedChunk("Vector databases store high-dimensional embeddings.", "rag_intro", 1, 0.72, {}),
        RetrievedChunk("RAG uses retrieved documents to generate grounded answers.", "rag_intro", 2, 0.70, {}),
        RetrievedChunk("There are three main variants of RAG: naive, advanced, and modular.", "rag_intro", 3, 0.68, {}),
    ]

    query = "How does RAG generate grounded answers?"
    reranked = llm_rerank(query, sample_chunks, top_k=3)

    print("=== RAG Reranking Results ===\n")
    for c in reranked:
        print(f"Chunk Index : {c.chunk_index}")
        print(f"Document ID : {c.doc_id}")
        print(f"Relevance   : {c.score}")
        print(f"Text        : {c.text[:55]}...\n")