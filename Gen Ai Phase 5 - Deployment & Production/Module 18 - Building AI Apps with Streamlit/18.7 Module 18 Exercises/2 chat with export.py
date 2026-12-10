import importlib.util
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
st.set_page_config(page_title="Conversation Export", page_icon="💾")
st.title("💾 AI Chat with Conversation Export")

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
        raise RuntimeError("Set OPENROUTER_API_KEY in your .env file before chatting.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


if "chat_export_messages" not in st.session_state:
    st.session_state["chat_export_messages"] = []

messages = st.session_state["chat_export_messages"]

with st.sidebar:
    st.header("Settings")
    model = st.text_input(
        "Model",
        value="nvidia/nemotron-3.5-lightning:free",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
    )
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
    )
    st.divider()
    st.header("Export")
    st.download_button(
        "Download Conversation (.json)",
        data=_helpers.export_messages_json(messages),
        file_name="conversation.json",
        mime="application/json",
        disabled=not messages,
    )
    if st.button("Clear conversation"):
        messages.clear()
        st.rerun()

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Write a message..."):
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        with st.chat_message("assistant"):
            with st.spinner("Generating response..."):
                response = get_client().chat.completions.create(
                    model=model.strip(),
                    messages=[
                        {"role": "system", "content": system_prompt},
                        *messages,
                    ],
                    max_tokens=1024,
                    temperature=temperature,
                )
            answer = response.choices[0].message.content or ""
            st.markdown(answer)
        messages.append({"role": "assistant", "content": answer})
        st.rerun()
    except (OpenAIError, RuntimeError) as error:
        st.error(f"Chat request failed: {error}")
