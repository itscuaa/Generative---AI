import json
import os
import subprocess
import sys
from pathlib import Path
import requests
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]])
    )

st.set_page_config(page_title="Content Studio (OpenRouter)", page_icon="✍️", layout="wide")
st.title("✍️ Multi-Agent Content Studio (OpenRouter)")

BACKEND = os.environ.get("CONTENT_BACKEND_URL", "http://localhost:8000")

if "job_id" not in st.session_state:
    st.session_state.job_id = None
if "articles" not in st.session_state:
    st.session_state.articles = []

with st.sidebar:
    st.header("Content Brief")
    topic = st.text_input("Topic", placeholder="e.g. Building RAG Systems in Production")
    keyword = st.text_input("Primary Keyword", placeholder="e.g. RAG pipeline")
    audience = st.selectbox("Target Audience", [
        "software developers", "data scientists", "product managers",
        "business executives", "technical beginners",
    ])
    tone = st.selectbox("Tone", ["professional", "conversational", "technical", "educational"])
    words = st.slider("Target Word Count", 400, 2000, 800, step=100)
    model = st.selectbox(
        "OpenRouter Model",
        [
            "openai/gpt-4o-mini",
            "openai/gpt-4o",
            "anthropic/claude-sonnet-4.5",
            "google/gemini-2.5-flash",
            "meta-llama/llama-3.3-70b-instruct",
            "openrouter/free",
        ],
    )

    generate = st.button(
        "🚀 Generate Article",
        disabled=not (topic and keyword),
        use_container_width=True,
    )

    if st.session_state.articles:
        st.divider()
        st.header("Past Articles")
        for i, art in enumerate(reversed(st.session_state.articles)):
            st.caption(f"📄 {art['topic'][:40]}...")

col_progress, col_article = st.columns([1, 2])

with col_progress:
    st.subheader("Pipeline Progress")
    pipeline_steps = {
        "Researcher": "🔍",
        "Writer": "✍️",
        "Editor": "📝",
        "SEO": "🎯",
    }
    step_placeholders = {name: st.empty() for name in pipeline_steps}
    for name, icon in pipeline_steps.items():
        step_placeholders[name].markdown(f"{icon} **{name}** - waiting...")
    log_placeholder = st.empty()

with col_article:
    st.subheader("Generated Article")
    article_placeholder = st.empty()
    article_placeholder.info("Your article will appear here once generation is complete.")

if generate and topic and keyword:
    st.session_state.job_id = None
    try:
        resp = requests.post(
            f"{BACKEND}/jobs",
            json={
                "topic": topic,
                "audience": audience,
                "tone": tone,
                "target_words": words,
                "primary_keyword": keyword,
                "model": model,
            },
            timeout=10,
        )
        resp.raise_for_status()
        job_id = resp.json()["job_id"]
        st.session_state.job_id = job_id

        logs: list[str] = []
        with requests.get(
            f"{BACKEND}/jobs/{job_id}/stream", stream=True, timeout=300
        ) as stream:
            for line in stream.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8") if isinstance(line, bytes) else line
                if not line.startswith("data: "):
                    continue

                data = json.loads(line[6:])
                etype = data.get("type")

                if etype == "progress":
                    msg = data.get("message", "")
                    logs.append(msg)
                    log_placeholder.markdown("\n\n".join(f"• {l}" for l in logs[-6:]))

                    for name, icon in pipeline_steps.items():
                        if name.lower() in msg.lower():
                            step_placeholders[name].markdown(f"🔄 **{name}** - running...")

                elif etype == "done":
                    for name, icon in pipeline_steps.items():
                        step_placeholders[name].markdown(f"✅ **{name}** - complete")

                    result = data.get("result", "")
                    article_placeholder.markdown(result)
                    st.session_state.articles.append({
                        "topic": topic,
                        "keyword": keyword,
                        "content": result,
                    })

                    with col_article:
                        st.download_button(
                            "⬇️ Download Article (.md)",
                            data=result,
                            file_name=f"{topic.replace(' ', '_').lower()}.md",
                            mime="text/markdown",
                        )
                    break

                elif etype == "error":
                    st.error(f"Pipeline failed: {data.get('message')}")
                    break

    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to backend. Start it with: `uvicorn backend.main:app --reload` or run `python run.py`")
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
