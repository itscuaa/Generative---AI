"""Module 18 Streamlit exercises (helper logic + offline smoke test)."""

import asyncio
import json
import time
import os
from dataclasses import dataclass, field


# Exercise 1: Concurrent model comparison helper
async def _call_single_model(
    client,
    model: str,
    prompt: str,
    temperature: float = 0.3,
) -> dict:
    start = time.perf_counter()
    resp = await asyncio.to_thread(
        client.chat.completions.create,
        model=model,
        max_tokens=256,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    usage = getattr(resp, "usage", None)
    input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
    return {
        "model": model,
        "text": resp.choices[0].message.content or "",
        "latency_ms": elapsed_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens": getattr(usage, "total_tokens", 0) if usage else 0,
    }


async def compare_models_async(
    client,
    prompt: str,
    models: list[str],
    temperature: float = 0.3,
) -> list[dict]:
    return list(
        await asyncio.gather(
            *[_call_single_model(client, model, prompt, temperature) for model in models]
        )
    )


# Exercise 2: Export conversation to JSON
def export_messages_json(messages: list[dict]) -> str:
    return json.dumps(messages, indent=2, ensure_ascii=False)


# Exercise 3: Base64 image payload helper
def build_image_qa_messages(image_bytes: bytes, mime_type: str, question: str) -> list[dict]:
    import base64

    b64 = base64.standard_b64encode(image_bytes).decode("ascii")
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
            ],
        }
    ]


# Exercise 4: Usage analytics tracker
@dataclass
class SessionAnalytics:
    total_queries: int = 0
    total_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def record(self, tokens: int, latency_ms: float) -> None:
        self.total_queries += 1
        self.total_tokens += tokens
        self.latencies_ms.append(latency_ms)

    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return round(sum(self.latencies_ms) / len(self.latencies_ms), 2)


if __name__ == "__main__":
    analytics = SessionAnalytics()
    analytics.record(320, 410.5)
    analytics.record(280, 350.0)
    exported = export_messages_json([{"role": "user", "content": "Hello"}])
    img_msgs = build_image_qa_messages(b"fake-png", "image/png", "What is in this image?")

    print("Exported JSON:", exported)
    print("Image payload keys:", list(img_msgs[0].keys()))
    print("Analytics:", analytics.total_queries, analytics.total_tokens, analytics.avg_latency_ms)
