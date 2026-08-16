# RAG Knowledge Base Demo

A small, self-contained RAG (retrieval-augmented generation) chatbot with a web UI.
Built as a portfolio piece — same architecture pattern as the production RAG
Telegram bot (Supabase pgvector + NVIDIA NIM embeddings + Claude agent), but
with a local in-memory vector store instead of Supabase, so it runs anywhere
with zero infrastructure and doesn't touch any production data.

## What it does

1. Reads every `.txt`/`.md` file in `docs/`, splits them into overlapping chunks.
2. Embeds each chunk with **NVIDIA NIM** (`nv-embedqa-e5-v5`).
3. On each question, embeds the question and retrieves the top-k most similar
   chunks by cosine similarity.
4. Sends those chunks to **Claude** as context, with a system prompt that
   forces it to answer only from what's retrieved — and to say "I don't know"
   rather than hallucinate when the knowledge base doesn't cover the question.
5. Shows the retrieved sources (with similarity scores) alongside every answer,
   so retrieval quality is visible, not a black box.

## Setup

```bash
pip install -r requirements.txt

export NVIDIA_API_KEY=your_key_here      # free tier: https://build.nvidia.com
export ANTHROPIC_API_KEY=your_key_here   # https://console.anthropic.com

streamlit run app.py
```

Or skip the environment variables and paste both keys directly into the
sidebar when the app opens.

## Try it

Sample documents are already in `docs/` (a product FAQ and an internal
policy reference). Ask things like:

- "What's the return policy?"
- "How many vacation days do I get?"
- "Can I cancel my order after placing it?"
- "What's the company's stance on cryptocurrency?" — a question the docs
  don't cover, to see the honest "I don't know" behavior in action.

Drop your own `.txt`/`.md` files into `docs/` to index different content —
the app re-indexes automatically when the folder path changes.

## Why this exists

This is a from-scratch rebuild of the retrieval + generation pattern used in
an existing production RAG bot, packaged as a standalone web demo for
portfolio/interview purposes:

- **Retrieval**: chunking, embeddings, cosine-similarity ranking — same NIM
  embedding provider as production, swapped from Supabase pgvector to an
  in-memory NumPy matrix so the demo needs no database.
- **Generation**: Claude with a strict "answer only from context" system
  prompt, same hallucination-avoidance behavior that was explicitly tested
  in the production bot.
- **Interface**: Streamlit, chosen because it's the fastest way to put a
  working chat UI in front of retrieval logic and inspect what's actually
  being retrieved per question.

## Notes on scaling this up

- Swap `LocalKnowledgeBase` (in-memory NumPy) for Supabase pgvector or another
  vector DB once the document count grows past a few thousand chunks — the
  `retrieve()` interface stays the same.
- Chunking is a simple sliding window; a production version would likely
  chunk by semantic boundaries (headings, paragraphs) instead.
- No conversation memory yet — each question is independent. Multi-turn
  context would need the chat history added to each retrieval call.
