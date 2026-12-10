# 19.6 RAG Endpoint
import os
import time
from typing import Optional
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()

DEFAULT_EMBED_MODEL = os.environ.get(
    "OPENROUTER_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b:free"
)


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    collection_name: str = Field(default="default")
    k: int = Field(default=5, ge=1, le=20)
    model: str = Field(default="openrouter/free")
    metadata_filter: Optional[dict] = None


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float


@router.post("/rag/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest, req: Request) -> RAGResponse:
    start = time.perf_counter()
    oai = req.app.state.openai

    emb_resp = await oai.embeddings.create(
        model=DEFAULT_EMBED_MODEL,
        input=[request.query],
    )
    q_vector = emb_resp.data[0].embedding

    collection = getattr(req.app.state, "chroma_collections", {}).get(request.collection_name)
    if collection is None:
        raise HTTPException(
            status_code=404,
            detail=f"Collection '{request.collection_name}' not found.",
        )

    query_kwargs: dict = {
        "query_embeddings": [q_vector],
        "n_results": min(request.k, max(collection.count(), 1)),
        "include": ["documents", "distances", "metadatas"],
    }
    if request.metadata_filter:
        query_kwargs["where"] = request.metadata_filter

    results = collection.query(**query_kwargs)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if not chunks:
        return RAGResponse(
            answer="No relevant documents found.",
            sources=[],
            chunks_used=0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    context = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{chunk}"
        for chunk, m in zip(chunks, metas)
    )

    response = await oai.chat.completions.create(
        model=request.model,
        max_tokens=1024,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the provided context. "
                    "If the context is insufficient, say so clearly. Do not hallucinate."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {request.query}",
            },
        ],
    )
    sources = [
        {"text": chunk[:100], "score": round(1 - dist / 2, 4), **meta}
        for chunk, dist, meta in zip(chunks, dists, metas)
    ]
    return RAGResponse(
        answer=response.choices[0].message.content or "",
        sources=sources,
        chunks_used=len(chunks),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )


@router.post("/rag/index")
async def index_documents(req: Request, body: dict) -> dict:
    collection_name = body.get("collection_name", "default")
    documents = body.get("documents", [])
    if not documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    if not hasattr(req.app.state, "chroma_collections"):
        import chromadb

        req.app.state.chroma_client = chromadb.Client()
        req.app.state.chroma_collections = {}

    if collection_name not in req.app.state.chroma_collections:
        req.app.state.chroma_collections[collection_name] = (
            req.app.state.chroma_client.get_or_create_collection(
                collection_name, metadata={"hnsw:space": "cosine"}
            )
        )

    col = req.app.state.chroma_collections[collection_name]
    oai = req.app.state.openai
    texts = [d["text"] for d in documents]
    metas = [d.get("metadata", {}) for d in documents]

    emb_resp = await oai.embeddings.create(model=DEFAULT_EMBED_MODEL, input=texts)
    embeddings = [e.embedding for e in sorted(emb_resp.data, key=lambda x: x.index)]

    col.add(
        ids=[f"{collection_name}_{i}_{abs(hash(t)) % 10**8}" for i, t in enumerate(texts)],
        documents=texts,
        embeddings=embeddings,
        metadatas=metas,
    )
    return {"indexed": len(documents), "collection": collection_name, "total": col.count()}


if __name__ == "__main__":
    from pathlib import Path
    import uvicorn

    uvicorn.run(
        "app_19_6:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        app_dir=str(Path(__file__).resolve().parent),
    )
