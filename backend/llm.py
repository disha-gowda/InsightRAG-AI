"""LLM integration for answer generation."""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from backend.citation import (
    AnswerResult,
    build_citations,
    compute_confidence,
    format_context_for_llm,
)
from backend.prompt import RAG_SYSTEM_PROMPT, RAG_USER_PROMPT
from backend.retriever import RetrievedChunk, retrieve
from backend.utils import get_env
from backend.vector_store import VectorStore

logger = logging.getLogger("insightrag.llm")


def _call_openai(system: str, user: str) -> Optional[str]:
    api_key = get_env("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        model = get_env("OPENAI_MODEL", "gpt-4o-mini")
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.error("OpenAI call failed: %s", exc)
        return None


def _call_gemini(system: str, user: str) -> Optional[str]:
    api_key = get_env("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model_name = get_env("GEMINI_MODEL", "gemini-1.5-flash")
        model = genai.GenerativeModel(model_name, system_instruction=system)
        response = model.generate_content(user)
        return response.text.strip()
    except Exception as exc:
        logger.error("Gemini call failed: %s", exc)
        return None


def _fallback_answer(question: str, context: str, retrieved: List[RetrievedChunk]) -> str:
    """Extractive fallback when no LLM API key is configured."""
    if not retrieved:
        return "Not Found."

    question_lower = question.lower()
    keywords = [w for w in re.findall(r"\w+", question_lower) if len(w) > 3]

    best_chunk = retrieved[0].text
    best_score = 0
    for item in retrieved:
        text_lower = item.text.lower()
        score = sum(1 for kw in keywords if kw in text_lower) + item.score
        if score > best_score:
            best_score = score
            best_chunk = item.text

    lines = [line.strip() for line in best_chunk.split("\n") if line.strip()]
    if not lines:
        return "Not Found."

    for line in lines:
        line_lower = line.lower()
        if any(kw in line_lower for kw in keywords):
            return line

    return lines[0] if lines else "Not Found."


def generate_answer(
    question: str,
    retrieved: List[RetrievedChunk],
    provider: str = "auto",
) -> str:
    """Generate an answer from retrieved context."""
    if not retrieved:
        return "Not Found."

    context = format_context_for_llm(retrieved)
    user_prompt = RAG_USER_PROMPT.format(context=context, question=question)

    answer: Optional[str] = None
    if provider in ("auto", "openai"):
        answer = _call_openai(RAG_SYSTEM_PROMPT, user_prompt)
    if answer is None and provider in ("auto", "gemini"):
        answer = _call_gemini(RAG_SYSTEM_PROMPT, user_prompt)
    if answer is None:
        logger.info("No LLM API available; using extractive fallback")
        answer = _fallback_answer(question, context, retrieved)

    return answer or "Not Found."


def ask(
    question: str,
    vector_store: VectorStore,
    top_k: int = 5,
    provider: str = "auto",
) -> AnswerResult:
    """Full RAG pipeline: retrieve, generate, cite."""
    retrieved = retrieve(question, vector_store, top_k=top_k)
    answer = generate_answer(question, retrieved, provider=provider)
    citations = build_citations(retrieved)
    confidence = compute_confidence(retrieved, answer)

    return AnswerResult(
        answer=answer,
        citations=citations,
        confidence=confidence,
        retrieved_chunks=retrieved,
    )
