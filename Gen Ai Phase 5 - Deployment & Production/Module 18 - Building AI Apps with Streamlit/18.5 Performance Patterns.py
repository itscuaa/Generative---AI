# 18.5 Performance Patterns
import json
import tempfile
from pathlib import Path
import chromadb
import streamlit as st


@st.cache_resource
def get_vector_store(persist_dir: str | None = None):
    target_dir = persist_dir or str(Path(tempfile.gettempdir()) / "chroma_cache_demo")
    client = chromadb.PersistentClient(path=target_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


@st.cache_data(ttl=3600)
def load_benchmark_results(filepath: str) -> list[dict]:
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    import time

    progress = st.progress(0, text="Indexing documents...")
    status = st.empty()
    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing {name} ({len(text)} chars)...")
        time.sleep(0.3)
        progress.progress((i + 1) / max(len(texts), 1), text=f"Indexed {i + 1}/{len(texts)}")
    progress.empty()
    status.empty()
    st.success(f"Indexed {len(texts)} documents.")


if __name__ == "__main__":
    st.set_page_config(page_title="Streamlit Cache & Progress Demo", page_icon="⚡")
    st.title("Streamlit Cache & Progress Demo")

    st.subheader("Document Indexing")
    st.caption("Progress saat indexing dokumen")

    collection = get_vector_store()

    demo_bench_file = Path(tempfile.gettempdir()) / "demo_benchmark_results.json"
    if not demo_bench_file.exists():
        demo_bench_file.write_text(
            json.dumps([{"model": "openrouter/free", "score": 0.91}]),
            encoding="utf-8",
        )
    bench_results = load_benchmark_results(str(demo_bench_file))

    texts = ["RAG fundamentals content...", "Advanced RAG content...", "Memory systems content..."]
    filenames = ["rag.md", "advanced_rag.md", "memory.md"]

    if "indexed_done" not in st.session_state:
        st.session_state.indexed_done = False

    if not st.session_state.indexed_done:
        index_with_progress(texts=texts, filenames=filenames)
        st.session_state.indexed_done = True
    else:
        st.progress(1.0)
        c1, c2 = st.columns([4, 1])
        c1.markdown(":green[**100% completed**]")
        c2.markdown(f"<div style='text-align:right'>{len(texts)}/{len(texts)}</div>", unsafe_allow_html=True)
        st.success(f"Indexed {len(texts)} documents.")

    st.divider()
    st.subheader("Status")
    st.markdown(f"✅ Vector store initialized (`{collection.name}`)")
    st.markdown(f"✅ Benchmark results loaded ({len(bench_results)} entry)")
    st.markdown("✅ Document indexing completed")
