import os, json, re
from openai import OpenAI
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
)

DEFAULT_CHAT_MODEL = "openrouter/free"


def resolve_chat_model(model: str | None) -> str:
    return model or os.environ.get("OPENROUTER_CHAT_MODEL", DEFAULT_CHAT_MODEL)


def _parse_score(content: str | None) -> float:
    raw = (content or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return 0.0
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            score_match = re.search(r'"score"\s*:\s*([0-9]+(?:\.[0-9]+)?)', raw)
            return float(score_match.group(1)) if score_match else 0.0
    return float(data.get("score", 0.0))


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float      # 0-1: answer supported by context
    answer_relevance: float  # 0-1: answer addresses the question
    context_recall: float    # 0-1: context contains ground truth info

def evaluate_faithfulness(answer: str, context: str, model: str | None = None) -> float:
    """
    Score how faithfully the answer is grounded in the context.
    1.0 = every claim in the answer is supported by context
    0.0 = answer contains claims not in context
    """
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=1024,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": """Score how faithfully the answer is grounded in the context.
Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}""",
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nAnswer:\n{answer}",
            },
        ],
    )
    return _parse_score(response.choices[0].message.content)

def evaluate_answer_relevance(question: str, answer: str, model: str | None = None) -> float:
    """Score how well the answer addresses the question."""
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=1024,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": 'Score how well the answer addresses the question. Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nAnswer: {answer}",
            },
        ],
    )
    return _parse_score(response.choices[0].message.content)

def evaluate_context_recall(context: str, ground_truth: str, model: str | None = None) -> float:
    """Score whether the context contains the key information from ground truth."""
    response = openrouter_client.chat.completions.create(
        model=resolve_chat_model(model),
        max_tokens=1024,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": 'Score how much of the ground truth information is present in the context. Return JSON: {"score": <float 0.0-1.0>, "reason": "<one sentence>"}',
            },
            {
                "role": "user",
                "content": f"Ground truth: {ground_truth}\n\nContext: {context}",
            },
        ],
    )
    return _parse_score(response.choices[0].message.content)

def run_rag_eval(test_cases: list[dict], pipeline: "RAGPipeline") -> list[RAGEvalResult]:
    """
    Run evaluation across a test set.
    Each test case: {"question": str, "ground_truth": str}
    """
    results = []
    for case in test_cases:
        output = pipeline.query(case["question"])
        sources = output.get("sources", [])
        context = "\n\n".join(
            source.get("text") or source.get("doc_id", "")
            for source in sources
        )
        faithfulness = evaluate_faithfulness(output["answer"], context)
        answer_relevance = evaluate_answer_relevance(case["question"], output["answer"])
        context_recall = evaluate_context_recall(context, case["ground_truth"])

        results.append(RAGEvalResult(
            question=case["question"],
            answer=output["answer"],
            context=context,
            ground_truth=case["ground_truth"],
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
        ))
    return results

def print_eval_report(results: list[RAGEvalResult]) -> None:
    print(f"{'Metric':<22}{'Mean':>8}{'Min':>8}{'Max':>8}")
    print("-" * 50)
    for metric in ["faithfulness", "answer_relevance", "context_recall"]:
        scores = [getattr(r, metric) for r in results]
        print(f"{metric:<22}{sum(scores)/len(scores):>8.3f}{min(scores):>8.3f}{max(scores):>8.3f}")
    print(f"\nTotal evaluated: {len(results)} questions")


if __name__ == "__main__":
    class _DemoPipeline:
        def query(self, question: str) -> dict:
            if "rag" in question.lower():
                return {
                    "answer": "RAG retrieves relevant external documents at inference time and injects them into the prompt to ground the LLM answer.",
                    "sources": [
                        {
                            "doc_id": "doc_001",
                            "text": "RAG combines retrieval and generation by injecting relevant external documents into the LLM context window at inference time.",
                        }
                    ],
                }
            return {
                "answer": "ChromaDB is a local open-source vector database used to store embeddings and run similarity search.",
                "sources": [
                    {
                        "doc_id": "doc_002",
                        "text": "ChromaDB is an open-source vector database that stores embeddings for fast similarity search.",
                    }
                ],
            }

    test_cases = [
        {
            "question": "How does RAG work?",
            "ground_truth": "RAG retrieves external documents and passes them into the LLM context at inference time.",
        },
        {
            "question": "What is ChromaDB used for?",
            "ground_truth": "ChromaDB stores embeddings and performs similarity search.",
        },
    ]

    results = run_rag_eval(test_cases, _DemoPipeline())
    print_eval_report(results)