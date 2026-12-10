# 18.2 Minimal Chat App (OpenRouter + Streamlit)
# Run with: streamlit run "18.2 Minimal Chat App.py"
import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="centered")
st.title("AI Chat")


@st.cache_resource
def get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum disetel di file .env atau environment.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


client = get_client()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    model = st.selectbox(
        "Model",
        [
            os.environ.get("OPENROUTER_CHAT_MODEL", "openrouter/free"),
            "openrouter/free",
            "openai/gpt-4o-mini",
        ],
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, step=0.05)
    max_tokens = st.number_input("Max tokens", min_value=64, max_value=4096, value=1024, step=64)
    system_prompt = st.text_area(
        "System prompt",
        value="You are a helpful and concise AI assistant.",
        height=100,
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    def _stream_tokens():
        api_messages = [{"role": "system", "content": system_prompt}, *st.session_state.messages]
        stream = client.chat.completions.create(
            model=model,
            max_tokens=int(max_tokens),
            temperature=temperature,
            messages=api_messages,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    with st.chat_message("assistant"):
        response_text = st.write_stream(_stream_tokens())
    st.session_state.messages.append({"role": "assistant", "content": response_text})
