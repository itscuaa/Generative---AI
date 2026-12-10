import importlib.util
import os
import sys
import time
import uuid
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
st.set_page_config(page_title="RAG Analytics", page_icon="📈", layout="wide")

_helper_path = Path(__file__).resolve().parents[1] / "18.7 Exercises.py"
_helper_spec = importlib.util.spec_from_file_location("module18_exercise_helpers", _helper_path)
if _helper_spec is None or _helper_spec.loader is None:
    raise ImportError(f"Cannot load exercise helpers: {_helper_path}")
_helpers = importlib.util.module_from_spec(_helper_spec)
sys.modules[_helper_spec.name] = _helpers
_helper_spec.loader.exec_module(_helpers)

DEFAULT_EMBED_MODEL = os.environ.get(
    "OPENROUTER_EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b:free",
)


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your .env file before using RAG.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


def get_collection():
    return get_chroma_client().get_or_create_collection(
        st.session_state["rag_collection_name"],
        metadata={"hnsw:space": "cosine"},
    )


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = get_client().embeddings.create(model=DEFAULT_EMBED_MODEL, input=texts)
    return [
        item.embedding
        for item in sorted(response.data, key=lambda item: item.index)
    ]


if "rag_collection_name" not in st.session_state:
    st.session_state["rag_collection_name"] = f"rag_{uuid.uuid4().hex[:12]}"
if "rag_indexed_files" not in st.session_state:
    st.session_state["rag_indexed_files"] = []
if "rag_messages" not in st.session_state:
    st.session_state["rag_messages"] = []
if "rag_analytics" not in st.session_state:
    st.session_state["rag_analytics"] = _helpers.SessionAnalytics()

collection = get_collection()
analytics = st.session_state["rag_analytics"]

with st.sidebar:
    st.header("Session Analytics")
    st.metric("Total Queries", analytics.total_queries)
    st.metric("Total Tokens", f"{analytics.total_tokens:,}")
    st.metric("Avg Retrieval Latency", f"{analytics.avg_latency_ms} ms")

    st.divider()
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt or .md files",
        type=["txt", "md"],
        accept_multiple_files=True,
        key="rag_uploads",
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name in st.session_state["rag_indexed_files"]:
                continue
            text = uploaded_file.getvalue().decode("utf-8", errors="replace")
            chunks = chunk_text(text)
            if not chunks:
                st.warning(f"{uploaded_file.name} is empty.")
                continue
            try:
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    embeddings = embed_texts(chunks)
                    batch_id = uuid.uuid4().hex
                    collection.add(
                        ids=[f"{batch_id}_{index}" for index in range(len(chunks))],
                        documents=chunks,
                        embeddings=embeddings,
                        metadatas=[
                            {"source": uploaded_file.name, "chunk": index}
                            for index in range(len(chunks))
                        ],
                    )
                st.session_state["rag_indexed_files"].append(uploaded_file.name)
                st.success(f"{uploaded_file.name}: {len(chunks)} chunks indexed")
            except (OpenAIError, RuntimeError) as error:
                st.error(f"Could not index {uploaded_file.name}: {error}")

    if st.session_state["rag_indexed_files"]:
        for filename in st.session_state["rag_indexed_files"]:
            st.caption(f"✓ {filename}")

    chunks_to_retrieve = st.slider("Chunks to retrieve", 1, 8, 4)
    if st.button("Reset session"):
        st.session_state["rag_messages"] = []
        st.session_state["rag_analytics"] = _helpers.SessionAnalytics()
        st.rerun()

st.title("📈 RAG Chat with Usage Analytics")

for message in st.session_state["rag_messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved sources"):
                for source in message["sources"]:
                    st.caption(source["filename"])
                    st.write(source["text"])

if question := st.chat_input("Ask about your documents..."):
    if collection.count() == 0:
        st.warning("Upload a .txt or .md document before asking a question.")
    else:
        st.session_state["rag_messages"].append(
            {"role": "user", "content": question}
        )
        try:
            with st.spinner("Searching documents and generating an answer..."):
                start = time.perf_counter()
                query_embedding = embed_texts([question])[0]
                result = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(chunks_to_retrieve, collection.count()),
                    include=["documents", "metadatas"],
                )
                documents = result["documents"][0]
                metadatas = result["metadatas"][0]
                context = "\n\n---\n\n".join(documents)
                response = get_client().chat.completions.create(
                    model=os.environ.get("OPENROUTER_CHAT_MODEL", "openrouter/free"),
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Answer using only the document context. "
                                "If the answer is not in the context, say so.\n\n"
                                f"Document context:\n{context}"
                            ),
                        },
                        {"role": "user", "content": question},
                    ],
                    max_tokens=1024,
                )
                answer = response.choices[0].message.content or ""
                usage = getattr(response, "usage", None)
                tokens = getattr(usage, "total_tokens", 0) if usage else 0
                latency_ms = (time.perf_counter() - start) * 1000

            analytics.record(tokens=tokens, latency_ms=latency_ms)
            st.session_state["rag_messages"].append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": [
                        {
                            "filename": metadata.get("source", "Unknown"),
                            "text": document,
                        }
                        for document, metadata in zip(documents, metadatas)
                    ],
                }
            )
            st.rerun()
        except (OpenAIError, RuntimeError) as error:
            st.error(f"RAG request failed: {error}")
