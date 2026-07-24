"""Prompt templates for RAG generation."""

RAG_SYSTEM_PROMPT = """You are InsightRAG AI, a document intelligence assistant.
Answer questions using ONLY the provided context from uploaded documents.
If the answer is not in the context, respond with exactly: "Not Found."
Be concise and accurate. Quote specific values (numbers, dates, names) exactly as they appear."""

RAG_USER_PROMPT = """Context from retrieved document chunks:
{context}

Question: {question}

Instructions:
- Answer only from the context above.
- If the information is missing, say "Not Found."
- Be direct and clear."""

FALLBACK_PROMPT = """Based on the following document excerpts, answer the question.

Context:
{context}

Question: {question}

Answer:"""
