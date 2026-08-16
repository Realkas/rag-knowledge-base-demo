"""
Streamlit RAG demo — chat over MK:translations' support knowledge base using
NVIDIA NIM embeddings for retrieval and Claude for generation.

Local run:
    export NVIDIA_API_KEY=...
    export ANTHROPIC_API_KEY=...
    streamlit run app.py

Deployed (Streamlit Community Cloud): keys come from st.secrets, configured
in the app dashboard — never committed to the repo.
"""

import os
import streamlit as st
from dotenv import load_dotenv
from rag_core import LocalKnowledgeBase, answer_question, TOP_K

load_dotenv()

MAX_QUESTIONS_PER_SESSION = 15  # cost guard when running on the owner's baked-in keys


def _secret(name: str) -> str:
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""


st.set_page_config(page_title="RAG Knowledge Base Demo", page_icon="🔎", layout="wide")

st.title("🔎 MK:translations — Support Knowledge Base Demo")
st.caption(
    "Retrieval-augmented chatbot over MK:translations' support knowledge base. "
    "Embeddings: NVIDIA NIM · Generation: Claude · Retrieval: in-memory cosine similarity "
    "(local stand-in for the Supabase pgvector store used in production)."
)

# ---------- API key handling ----------
default_nvidia_key = os.environ.get("NVIDIA_API_KEY", "") or _secret("NVIDIA_API_KEY")
default_anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "") or _secret("ANTHROPIC_API_KEY")
using_owner_keys = bool(default_nvidia_key and default_anthropic_key)

with st.sidebar:
    st.header("Configuration")
    if using_owner_keys:
        st.success("Using built-in demo API keys.")
        with st.expander("Use your own API keys instead"):
            own_nvidia_key = st.text_input("NVIDIA_API_KEY", value="", type="password")
            own_anthropic_key = st.text_input("ANTHROPIC_API_KEY", value="", type="password")
        nvidia_key = own_nvidia_key or default_nvidia_key
        anthropic_key = own_anthropic_key or default_anthropic_key
    else:
        nvidia_key = st.text_input("NVIDIA_API_KEY", value="", type="password")
        anthropic_key = st.text_input("ANTHROPIC_API_KEY", value="", type="password")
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
if "question_count" not in st.session_state:
    st.session_state.question_count = 0

if using_owner_keys and not (own_nvidia_key or own_anthropic_key):
    remaining = MAX_QUESTIONS_PER_SESSION - st.session_state.question_count
    st.caption(f"Demo questions remaining this session: {max(remaining, 0)}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("Retrieved sources"):
                for source, score in msg["sources"]:
                    st.markdown(f"- `{source}` (similarity: {score:.2f})")

using_owner_keys_only = using_owner_keys and not (own_nvidia_key or own_anthropic_key)
if using_owner_keys_only and st.session_state.question_count >= MAX_QUESTIONS_PER_SESSION:
    st.warning(
        f"Demo limit reached ({MAX_QUESTIONS_PER_SESSION} questions per session). "
        "Reload the page, or add your own API keys in the sidebar to continue."
    )
    st.stop()

question = st.chat_input("Ask a question about the knowledge base...")

if question:
    if using_owner_keys_only:
        st.session_state.question_count += 1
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
