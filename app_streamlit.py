"""Streamlit chat UI over the same LangGraph agent used by the CLI.

Usage:
    streamlit run app_streamlit.py
"""
import uuid

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph
from src.observability.tracing import setup_tracing

setup_tracing()
st.set_page_config(page_title="Research Agent", page_icon=":mag:")
st.title("Research Agent")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []

for role, content in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)

query = st.chat_input("Ask something about the ingested papers...")
if query:
    st.session_state.history.append(("user", query))
    with st.chat_message("user"):
        st.markdown(query)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.graph.invoke(
                {"messages": [HumanMessage(content=query)]}, config
            )
            answer = result["messages"][-1].content
            st.markdown(answer)
    st.session_state.history.append(("assistant", answer))
