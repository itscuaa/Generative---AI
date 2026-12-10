import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
st.set_page_config(page_title="Model Comparison", page_icon="⚖️", layout="wide")
st.title("⚖️ Side-by-Side Model Comparison")

_helper_path = Path(__file__).resolve().parents[1] / "18.7 Exercises.py"
_helper_spec = importlib.util.spec_from_file_location("module18_exercise_helpers", _helper_path)
if _helper_spec is None or _helper_spec.loader is None:
    raise ImportError(f"Cannot load exercise helpers: {_helper_path}")
_helpers = importlib.util.module_from_spec(_helper_spec)
sys.modules[_helper_spec.name] = _helpers
_helper_spec.loader.exec_module(_helpers)


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your .env file before comparing models.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


with st.sidebar:
    st.header("Models")
    model_a = st.text_input("Model A", value="nvidia/nemotron-3.5-lightning:free")
    model_b = st.text_input("Model B", value="openrouter/free")
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
    )

prompt = st.text_area(
    "Prompt to compare",
    value="Explain how Generative AI works and give 3 practical examples of its use in everyday life.",
    height=120,
)

if st.button("Compare Models"):
    if not prompt.strip():
        st.error("Enter a prompt before starting the comparison.")
    elif not model_a.strip() or not model_b.strip():
        st.error("Enter both model names before starting the comparison.")
    else:
        try:
            with st.spinner("Querying selected models..."):
                results = asyncio.run(
                    _helpers.compare_models_async(
                        get_client(),
                        prompt,
                        [model_a.strip(), model_b.strip()],
                        temperature,
                    )
                )
            st.session_state["model_comparison_results"] = results
        except (OpenAIError, RuntimeError) as error:
            st.error(f"Model comparison failed: {error}")

results = st.session_state.get("model_comparison_results", [])
if results:
    columns = st.columns(2)
    for column, result in zip(columns, results):
        with column:
            st.markdown(f"### {result['model']}")
            metrics = st.columns(3)
            metrics[0].metric("Latency", f"{result['latency_ms']} ms")
            metrics[1].metric("Input Tokens", result["input_tokens"])
            metrics[2].metric("Output Tokens", result["output_tokens"])
            st.markdown(result["text"])
