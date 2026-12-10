import importlib.util
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
st.set_page_config(page_title="Image Q&A", page_icon="🖼️", layout="wide")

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
        raise RuntimeError("Set OPENROUTER_API_KEY in your .env file before analyzing images.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


with st.sidebar:
    st.header("Vision Settings")
    model = st.text_input(
        "Vision Model (OpenRouter)",
        value=os.environ.get("OPENROUTER_VISION_MODEL", "openrouter/free"),
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
    )
    st.caption("Supported image formats: PNG, JPG, JPEG")
    st.caption("Maximum image size: 10 MB")

image_column, question_column = st.columns(2)
with image_column:
    st.subheader("Uploaded Image")
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded_image:
        st.image(uploaded_image, use_container_width=True)

with question_column:
    st.subheader("Ask About Your Image")
    question = st.text_area(
        "Your Question",
        value=(
            "Describe everything you can see in this image, including the objects, "
            "colors, lighting, and background."
        ),
    )
    ask = st.button("🔍 Ask About Image", type="primary", use_container_width=True)

    st.subheader("AI Answer")
    if st.session_state.get("image_qa_answer"):
        st.markdown(st.session_state["image_qa_answer"])

    if ask:
        if uploaded_image is None:
            st.error("Upload an image first.")
        elif uploaded_image.size > 10 * 1024 * 1024:
            st.error("Image must be 10 MB or smaller.")
        elif not question.strip():
            st.error("Enter a question about the image.")
        elif not uploaded_image.type or not uploaded_image.type.startswith("image/"):
            st.error("The uploaded file does not have a supported image MIME type.")
        else:
            try:
                messages = _helpers.build_image_qa_messages(
                    uploaded_image.getvalue(),
                    uploaded_image.type,
                    question,
                )
                with st.spinner("Analyzing image..."):
                    response = get_client().chat.completions.create(
                        model=model.strip(),
                        messages=messages,
                        max_tokens=1024,
                        temperature=temperature,
                    )
                answer = response.choices[0].message.content or ""
                st.session_state["image_qa_answer"] = str(answer)
                st.rerun()
            except (OpenAIError, RuntimeError) as error:
                st.error(f"Image analysis failed: {error}")
