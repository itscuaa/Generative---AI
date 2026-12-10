import streamlit as st
from components.chat import init_session, render_messages

st.set_page_config(page_title="Multi-Page AI App", page_icon="🚀", layout="wide")
st.title("Multi-Page AI App")
st.write("Use the sidebar to navigate between Chat, RAG, and Evaluation pages.")

init_session("messages")
render_messages(st.session_state.messages)
