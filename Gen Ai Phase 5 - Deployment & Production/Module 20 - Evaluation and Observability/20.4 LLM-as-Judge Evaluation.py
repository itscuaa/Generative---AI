# 20.4 LLM-as-Judge Evaluation
import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


JUDGE_MODEL = (
    os.environ.get("OPENROUTER_CHAT_MODEL", "nvidia/nemotron-3.5-lightning:free")
    .removeprefix("openrouter/")
    .strip()
)


@dataclass
class EvalScore:
    score: float  # 0.0 - 1.0
    reasoning: str
    passed: bool


def _parse_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def judge(system: str, user: str, client: OpenAI | None = None) -> EvalScore:
    """Call the judge LLM and parse a structured score."""
    llm_client = client or _get_client()
    resp = llm_client.chat.completions.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    raw = resp.choices[0].message.content or "{}"
    data = _parse_json_payload(raw)
    score = float(data.get("score", 0.0))
    return EvalScore(
        score=score,
        reasoning=str(data.get("reasoning", "")),
        passed=score >= 0.7,
    )


def eval_faithfulness(answer: str, context: str, client: OpenAI | None = None) -> EvalScore:
    """Every claim in the answer must be supported by the context."""
    return judge(
        system="""Score whether the answer is fully grounded in the context.
1.0 = every claim is supported. 0.0 = answer contradicts or ignores context.
Return ONLY valid JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_answer_relevance(
    question: str, answer: str, client: OpenAI | None = None
) -> EvalScore:
    """The answer should directly and completely address the question."""
    return judge(
        system="""Score how well the answer addresses the question.
1.0 = completely and directly answers. 0.0 = irrelevant or evasive.
Return ONLY valid JSON: {"score": float, "reasoning": "one sentence"}""",
        user=f"Question: {question}\n\nAnswer: {answer}",
        client=client,
    )


def eval_hallucination(answer: str, context: str, client: OpenAI | None = None) -> EvalScore:
    """Detect whether the answer introduces facts not present in the context."""
    return judge(
        system="""Check whether the answer introduces facts NOT present in the context.
1.0 = no hallucination detected. 0.0 = clear hallucination found.
Return ONLY valid JSON: {"score": float, "reasoning": "one sentence", "hallucinated_claims": ["..."]}""",
        user=f"Context:\n{context}\n\nAnswer:\n{answer}",
        client=client,
    )


def eval_conciseness(
    question: str, answer: str, ideal_words: int = 100, client: OpenAI | None = None
) -> EvalScore:
    """Penalise unnecessary verbosity."""
    word_count = len(answer.split())
    ratio = min(ideal_words / max(word_count, 1), 1.0)
    llm_score = judge(
        system=f"""Score the answer's conciseness for the question.
Ideal length is around {ideal_words} words.
1.0 = perfectly concise. 0.0 = extremely verbose or padded.
Return ONLY valid JSON: {{"score": float, "reasoning": "one sentence"}}""",
        user=f"Question: {question}\n\nAnswer ({word_count} words): {answer}",
        client=client,
    )
    combined = 0.5 * llm_score.score + 0.5 * ratio
    return EvalScore(
        score=round(combined, 3),
        reasoning=llm_score.reasoning,
        passed=combined >= 0.7,
    )


@dataclass
class RAGEvalCase:
    question: str
    context: str
    answer: str
    ground_truth: str


def run_eval_suite(cases: list[RAGEvalCase], client: OpenAI | None = None) -> dict:
    results = []
    for case in cases:
        result = {
            "question": case.question,
            "faithfulness": eval_faithfulness(case.answer, case.context, client=client).score,
            "answer_relevance": eval_answer_relevance(
                case.question, case.answer, client=client
            ).score,
            "hallucination": eval_hallucination(
                case.answer, case.context, client=client
            ).score,
        }
        results.append(result)

    metrics = ["faithfulness", "answer_relevance", "hallucination"]
    summary = {
        m: round(sum(r[m] for r in results) / len(results), 4) for m in metrics
    }
    summary["n"] = len(results)
    return {"summary": summary, "results": results}


if __name__ == "__main__":
    sample_cases = [
        RAGEvalCase(
            question="What does RAG stand for?",
            context="RAG stands for Retrieval-Augmented Generation, connecting LLMs to external knowledge.",
            answer="RAG stands for Retrieval-Augmented Generation.",
            ground_truth="Retrieval-Augmented Generation",
        )
    ]
    report = run_eval_suite(sample_cases)
    print(json.dumps(report, indent=2))
