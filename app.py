"""
Streamlit RAG demo — chat over a local document set using NVIDIA NIM
embeddings for retrieval and Claude for generation.

Run:
    export NVIDIA_API_KEY=...
    export ANTHROPIC_API_KEY=...
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag_core import LocalKnowledgeBase, answer_question, TOP_K

load_dotenv()

st.set_page_config(page_title="RAG Knowledge Base Demo", page_icon="🔎", layout="wide")

st.title("🔎 RAG Knowledge Base Demo")
st.caption(
    "Retrieval-augmented chatbot over a local document set. "
    "Embeddings: NVIDIA NIM · Generation: Claude · Retrieval: in-memory cosine similarity "
    "(local stand-in for the Supabase pgvector store used in production)."
)

# ---------- API key handling ----------
with st.sidebar:
    st.header("Configuration")
    nvidia_key = st.text_input(
        "NVIDIA_API_KEY", value=os.environ.get("NVIDIA_API_KEY", ""), type="password"
    )
    anthropic_key = st.text_input(
        "ANTHROPIC_API_KEY", value=os.environ.get("ANTHROPIC_API_KEY", ""), type="password"
    )
    docs_dir = st.text_input("Documents folder", value="docs")
    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "1. Documents in the folder are chunked and embedded (NVIDIA NIM).\n"
        "2. Your question is embedded and compared by cosine similarity.\n"
        f"3. The top {TOP_K} matching chunks are sent to Claude as context.\n"
        "4. Claude answers *only* from that context — or says it doesn't know."
    )

if not nvidia_key or not anthropic_key:
    st.info("Enter both API keys in the sidebar to start.")
    st.stop()

# ---------- Build / cache the knowledge base ----------
if "kb" not in st.session_state or st.session_state.get("kb_docs_dir") != docs_dir:
    progress_bar = st.progress(0, text="Indexing documents...")

    def progress_cb(done, total):
        progress_bar.progress(done / total, text=f"Embedding chunks: {done}/{total}")

    try:
        kb = LocalKnowledgeBase.build(docs_dir, nvidia_key, progress_cb=progress_cb)
    except Exception as e:
        st.error(f"Failed to build knowledge base: {e}")
        st.stop()

    progress_bar.empty()
    st.session_state.kb = kb
    st.session_state.kb_docs_dir = docs_dir

    if not kb.chunks:
        st.warning(f"No .txt/.md files found in '{docs_dir}/'. Add some documents and reload.")
    else:
        st.success(f"Indexed {len(kb.chunks)} chunks from '{docs_dir}/'.")

kb = st.session_state.kb

# ---------- Chat interface ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Retrieved sources"):
                for source, score in msg["sources"]:
                    st.markdown(f"- `{source}` (similarity: {score:.2f})")

question = st.chat_input("Ask a question about the knowledge base...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            try:
                retrieved = kb.retrieve(question, nvidia_key, top_k=TOP_K)
                answer = answer_question(question, retrieved, anthropic_key)
            except Exception as e:
                answer = f"Error: {e}"
                retrieved = []

        st.markdown(answer)
        if retrieved:
            with st.expander("Retrieved sources"):
                for chunk, score in retrieved:
                    st.markdown(f"- `{chunk.source}` (similarity: {score:.2f})")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": [(c.source, float(s)) for c, s in retrieved] if retrieved else [],
        }
    )
