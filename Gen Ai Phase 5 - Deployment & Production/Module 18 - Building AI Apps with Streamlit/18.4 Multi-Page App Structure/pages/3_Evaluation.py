import streamlit as st

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
st.title("📊 Evaluation")

c1, c2, c3 = st.columns(3)
c1.metric("Faithfulness", "0.92")
c2.metric("Answer Relevance", "0.95")
c3.metric("Context Recall", "0.89")
