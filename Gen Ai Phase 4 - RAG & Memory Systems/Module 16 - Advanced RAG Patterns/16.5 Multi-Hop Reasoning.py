import os, json, re
from dataclasses import dataclass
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

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str,
    model: str | None = None,
) -> dict:
    """
    After a first retrieval round, ask the LLM via OpenRouter if additional queries
    are needed to fully answer the question.
    """
    response = openrouter_client.chat.completions.create(
        model=model or os.environ.get("OPENROUTER_CHAT_MODEL", "openrouter/free"),
        max_tokens=1024,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """Analyse whether the retrieved context fully answers the question.
If additional information is needed, return follow-up search queries.
Return JSON:
{"needs_more": true|false, "follow_up_queries": ["query1", "query2"]}""",
            },
            {
                "role": "user",
                "content": f"""Original question: {original_question}

Retrieved context:
{retrieved_context}

Partial answer: {answer_so_far}

Does the context fully answer the question? If not, what else needs to be retrieved?""",
            },
        ],
    )
    raw_content = (response.choices[0].message.content or "").strip()
    raw_content = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_content, flags=re.DOTALL).strip()
    return json.loads(raw_content)

def multi_hop_rag(
    question: str,
    retriever: "RAGRetriever",
    max_hops: int = 3,
    k_per_hop: int = 3,
) -> dict:
    """
    Multi-hop RAG: iteratively retrieve and check if more context is needed.
    Hop 1: Retrieve for original question
    Hop 2+: Use LLM to decide if more retrieval is needed and what to search for
    """
    all_chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]
        new_chunks = retriever.retrieve(current_query, k=k_per_hop)
        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        if hop == max_hops - 1:
            break  # last hop - skip follow-up check

        # Check if we need another hop
        context_so_far = "\n\n".join(c.text for c in all_chunks)
        check = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000],  # truncate for the check
            answer_so_far="[not yet generated]",
        )
        if not check.get("needs_more") or not check.get("follow_up_queries"):
            break
        next_query = check["follow_up_queries"][0]
        queries_used.append(next_query)
        print(f" Hop {hop + 2}: searching for '{next_query}'")

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used,
    }


if __name__ == "__main__":
    import pprint

    class _DemoRetriever:
        def __init__(self, docs: list[RetrievedChunk]):
            self.docs = docs

        def retrieve(self, query: str, k: int = 3) -> list[RetrievedChunk]:
            q_words = set(re.findall(r"\w+", query.lower()))
            scored = []
            for d in self.docs:
                d_words = set(re.findall(r"\w+", d.text.lower()))
                overlap = len(q_words & d_words) / max(len(q_words), 1)
                scored.append(
                    RetrievedChunk(
                        text=d.text,
                        doc_id=d.doc_id,
                        chunk_index=d.chunk_index,
                        score=round(overlap, 4),
                        metadata=d.metadata,
                    )
                )
            scored.sort(key=lambda c: c.score, reverse=True)
            return scored[:k]

    corpus = [
        RetrievedChunk("RAG retrieves relevant documents to provide context for LLMs.", "doc_001", 0, 0.0, {}),
        RetrievedChunk("Retrieved information helps reduce hallucinations in language models.", "doc_002", 1, 0.0, {}),
    ]

    retriever = _DemoRetriever(corpus)
    question = "How does RAG improve the accuracy of LLM answers?"
    result = multi_hop_rag(question, retriever, max_hops=3, k_per_hop=1)

    print()
    pprint.pprint(result, sort_dicts=False)