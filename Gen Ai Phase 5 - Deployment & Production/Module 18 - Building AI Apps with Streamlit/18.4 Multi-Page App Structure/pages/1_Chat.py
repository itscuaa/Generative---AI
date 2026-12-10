import os
import streamlit as st
from components.chat import init_session, render_messages
from utils.clients import get_openrouter_client

st.set_page_config(page_title="Chat", page_icon="💬", layout="centered")
st.title("💬 Chat")

client = get_openrouter_client()
init_session("chat_messages")
render_messages(st.session_state.chat_messages)

if prompt := st.chat_input("Type a message..."):
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    def _stream():
        stream = client.chat.completions.create(
            model=os.environ.get("OPENROUTER_CHAT_MODEL", "openrouter/free"),
            max_tokens=1024,
            messages=st.session_state.chat_messages,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    with st.chat_message("assistant"):
        reply = st.write_stream(_stream())
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
