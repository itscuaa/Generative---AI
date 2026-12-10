# 19.4 Request and Response Models
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="openrouter/free")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: Optional[str] = Field(default=None, max_length=10_000)
    stream: bool = False
    session_id: Optional[str] = Field(default=None, max_length=128)

    @field_validator("model")
    @classmethod
    def validate_model(cls, v: str) -> str:
        allowed = {
            "openrouter/free",
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4-5",
            "claude-sonnet-4-5",
            "google/gemma-4-26b-a4b-it:free",
        }
        if v not in allowed:
            raise ValueError(f"Model must be one of {allowed}")
        return v


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    use_reranking: bool = False
    metadata_filter: Optional[dict] = None
    model: str = Field(default="openrouter/free")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="nvidia/nemotron-3.5-embed-1b:free")


class ChatResponse(BaseModel):
    response: str
    session_id: Optional[str] = None
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str


if __name__ == "__main__":
    import pprint

    chat_req = ChatRequest(
        messages=[Message(role="user", content="What is RAG?")],
        model="claude-sonnet-4-5",
    )
    rag_req = RAGRequest(
        query="Explain Retrieval-Augmented Generation",
        collection_name="documents",
        k=3,
        model="claude-sonnet-4-5",
    )
    embed_req = EmbedRequest(
        texts=["Hello world", "What is RAG?"],
        model="text-embedding-3-small",
    )
    chat_resp = ChatResponse(
        response="RAG stands for Retrieval-Augmented Generation.",
        session_id="session_001",
        model="claude-sonnet-4-5",
        input_tokens=20,
        output_tokens=15,
        latency_ms=450.5,
    )
    health_resp = HealthResponse(
        status="healthy",
        uptime_s=120.5,
        version="1.0.0",
    )

    for label, model_obj in [
        ("CHAT REQUEST", chat_req),
        ("RAG REQUEST", rag_req),
        ("EMBED REQUEST", embed_req),
        ("CHAT RESPONSE", chat_resp),
        ("HEALTH RESPONSE", health_resp),
    ]:
        print(f"{label}:")
        pprint.pprint(model_obj.model_dump(), sort_dicts=False)
        print()
