"""
RAG engine: knowledge base construction, OpenAI embedding indexing, retrieval, and answer generation.
"""
from __future__ import annotations

import json
import logging
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import MOVIEQA_DIR, VECTOR_STORE_DIR, is_index_built
from ai_client import AIClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------
_client: AIClient | None = None
_embeddings: np.ndarray | None = None  # shape (N, D), L2-normalised
_metadata: list[dict[str, Any]] = []
_build_status: dict[str, Any] = {"status": "idle", "progress": 0, "total": 0, "error": None}
_build_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Initialisation helpers
# ---------------------------------------------------------------------------

def init_client(api_key: str, proxy: str | None = None) -> None:
    """Set the global OpenAI client (call this after key is saved)."""
    global _client
    _client = AIClient(api_key, proxy=proxy)


def get_build_status() -> dict[str, Any]:
    return dict(_build_status)


def _set_status(**kwargs: Any) -> None:
    _build_status.update(kwargs)


# ---------------------------------------------------------------------------
# Knowledge-base document construction
# ---------------------------------------------------------------------------

def _load_raw_data() -> tuple[list[dict], list[dict]]:
    movies_path = MOVIEQA_DIR / "movies.json"
    qa_path = MOVIEQA_DIR / "qa.json"
    with open(movies_path, encoding="utf-8") as f:
        movies: list[dict] = json.load(f)
    with open(qa_path, encoding="utf-8") as f:
        qa_items: list[dict] = json.load(f)
    return movies, qa_items


def _build_documents(movies: list[dict], qa_items: list[dict]) -> list[dict[str, Any]]:
    """
    Create a flat list of document dicts:
      - One per movie (basic metadata)
      - One per QA pair (question + correct answer)
    Each dict has keys: 'text', 'type', 'imdb_key', 'movie_name', ...
    """
    # Build imdb_key → movie lookup
    movie_map: dict[str, dict] = {m["imdb_key"]: m for m in movies}

    docs: list[dict[str, Any]] = []

    # Movie documents
    for movie in movies:
        name = movie.get("name", "Unknown")
        year = movie.get("year", "")
        genre = movie.get("genre", "")
        text = f"Movie: {name} ({year}). Genre: {genre}."
        docs.append(
            {
                "type": "movie",
                "imdb_key": movie["imdb_key"],
                "movie_name": name,
                "year": year,
                "genre": genre,
                "text": text,
            }
        )

    # QA documents
    for item in qa_items:
        imdb_key = item.get("imdb_key", "")
        movie = movie_map.get(imdb_key, {})
        movie_name = movie.get("name", imdb_key)
        question = item.get("question", "")
        answers: list[str] = item.get("answers", [])
        correct_index = item.get("correct_index")
        if correct_index is None or not answers:
            correct_answer = ""
            correct_index = 0
        else:
            correct_index = int(correct_index)
            correct_answer = answers[correct_index] if correct_index < len(answers) else ""
        # Build concise text for embedding
        text = (
            f"About the movie \"{movie_name}\": "
            f"Q: {question} "
            f"A: {correct_answer}"
        )
        docs.append(
            {
                "type": "qa",
                "qid": item.get("qid", ""),
                "imdb_key": imdb_key,
                "movie_name": movie_name,
                "question": question,
                "answers": answers,
                "correct_index": correct_index,
                "text": text,
            }
        )

    return docs


# ---------------------------------------------------------------------------
# Index build / load
# ---------------------------------------------------------------------------

def build_index(force: bool = False) -> None:
    """
    Embed all documents via OpenAI text-embedding-3-small and save to disk.
    Thread-safe via _build_lock.
    """
    global _embeddings, _metadata

    with _build_lock:
        if _build_status["status"] == "building":
            logger.warning("Index build already in progress.")
            return
        _set_status(status="building", progress=0, total=0, error=None)

    try:
        if _client is None:
            raise RuntimeError("OpenAI client not initialised. Call init_client() first.")

        logger.info("Loading MovieQA data…")
        movies, qa_items = _load_raw_data()
        docs = _build_documents(movies, qa_items)

        total = len(docs)
        _set_status(total=total)
        logger.info("Embedding %d documents via text-embedding-3-small…", total)

        texts = [d["text"] for d in docs]
        vectors: list[list[float]] = []

        batch_size = 100
        for i in range(0, total, batch_size):
            batch = texts[i : i + batch_size]
            batch_vectors = _client.embed(batch)
            vectors.extend(batch_vectors)
            _set_status(progress=min(i + batch_size, total))
            logger.info("Embedded %d / %d documents", _build_status["progress"], total)

        embeddings_np = np.array(vectors, dtype=np.float32)
        # L2-normalise for fast cosine via dot product
        norms = np.linalg.norm(embeddings_np, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        embeddings_np = embeddings_np / norms

        VECTOR_STORE_DIR.mkdir(exist_ok=True)
        np.save(str(VECTOR_STORE_DIR / "embeddings.npy"), embeddings_np)
        with open(VECTOR_STORE_DIR / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(docs, f, ensure_ascii=False, indent=2)

        _embeddings = embeddings_np
        _metadata = docs
        _set_status(status="ready", progress=total, total=total, error=None)
        logger.info("Embedding index built: %d documents.", total)

    except Exception as exc:
        logger.exception("Index build failed: %s", exc)
        _set_status(status="error", error=str(exc))
        return


def load_index() -> bool:
    """
    Load the cached embedding index from disk.
    Returns True if successful, False if cache does not exist.
    """
    global _embeddings, _metadata

    if not is_index_built():
        return False

    try:
        embeddings_np = np.load(str(VECTOR_STORE_DIR / "embeddings.npy"))
        with open(VECTOR_STORE_DIR / "metadata.json", encoding="utf-8") as f:
            docs = json.load(f)

        _embeddings = embeddings_np
        _metadata = docs
        _set_status(status="ready", progress=len(docs), total=len(docs), error=None)
        logger.info("Loaded embedding index from cache: %d documents.", len(docs))
        return True
    except Exception as exc:
        logger.error("Failed to load cached index: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Retrieve top-k documents using cosine similarity over OpenAI embeddings.
    """
    if _client is None:
        raise RuntimeError("OpenAI client not initialised.")
    if _embeddings is None or not _metadata:
        raise RuntimeError("Index not loaded. Call load_index() or build_index() first.")

    query_vec = np.array(_client.embed_single(query), dtype=np.float32)
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm

    scores = _embeddings @ query_vec  # cosine similarity (vectors are L2-normalised)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        doc = dict(_metadata[idx])
        doc["score"] = round(float(scores[idx]), 4)
        results.append(doc)
    return results


# ---------------------------------------------------------------------------
# Answer generation
# ---------------------------------------------------------------------------

def answer_question(query: str, context_docs: list[dict[str, Any]]) -> str:
    """
    Build a RAG prompt from retrieved documents and generate an answer via OpenAI.
    """
    if _client is None:
        raise RuntimeError("OpenAI client not initialised.")

    context_parts = []
    for i, doc in enumerate(context_docs, 1):
        context_parts.append(f"[{i}] {doc['text']}")
    context_str = "\n".join(context_parts)

    system_prompt = (
        "You are a knowledgeable movie assistant. "
        "Use the provided context to answer the user's question accurately. "
        "If the context contains relevant information, base your answer on it. "
        "If the context is insufficient, use your general knowledge but note the limitation. "
        "Answer in the same language as the question."
    )
    user_prompt = (
        f"Context (retrieved movie knowledge):\n{context_str}\n\n"
        f"Question: {query}\n\n"
        f"Please provide a helpful and accurate answer."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _client.chat(messages)


def answer_quiz(movie_name: str, question: str, choices: list[str]) -> dict[str, Any]:
    """
    Use RAG to answer a multiple-choice quiz question via OpenAI.
    Returns {chosen_index: int, explanation: str}.
    """
    if _client is None:
        raise RuntimeError("OpenAI client not initialised.")

    # Retrieve context relevant to this question
    search_query = f"{movie_name}: {question}"
    context_docs = retrieve(search_query, top_k=5)
    context_parts = [f"[{i+1}] {doc['text']}" for i, doc in enumerate(context_docs)]
    context_str = "\n".join(context_parts)

    choices_str = "\n".join(f"{i}. {c}" for i, c in enumerate(choices))

    system_prompt = (
        "You are a movie quiz expert. "
        "Given context and a multiple-choice question, select the correct answer. "
        "Respond ONLY in this exact JSON format:\n"
        '{"chosen_index": <0-based integer>, "explanation": "<brief explanation>"}\n'
        "Do not include any other text."
    )
    user_prompt = (
        f"Context:\n{context_str}\n\n"
        f"Movie: {movie_name}\n"
        f"Question: {question}\n\n"
        f"Choices (0-indexed):\n{choices_str}\n\n"
        f"Select the correct answer index and explain why."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    raw = _client.chat(messages, temperature=0.2)

    # Parse JSON response
    try:
        # Strip markdown code fences if present
        cleaned = raw.strip().strip("```json").strip("```").strip()
        result = json.loads(cleaned)
        chosen = int(result.get("chosen_index", 0))
        explanation = str(result.get("explanation", ""))
        return {"chosen_index": chosen, "explanation": explanation, "context": context_docs}
    except (json.JSONDecodeError, KeyError, ValueError):
        # Fallback: try to extract a digit from the response
        import re
        match = re.search(r'"chosen_index"\s*:\s*(\d)', raw)
        chosen = int(match.group(1)) if match else 0
        return {"chosen_index": chosen, "explanation": raw, "context": context_docs}


# ---------------------------------------------------------------------------
# Quiz data access
# ---------------------------------------------------------------------------

def get_random_question() -> dict[str, Any] | None:
    """Return a random QA item from the metadata (type == 'qa')."""
    if not _metadata:
        return None
    qa_docs = [d for d in _metadata if d.get("type") == "qa"]
    if not qa_docs:
        return None
    return dict(random.choice(qa_docs))


def get_question_by_qid(qid: str) -> dict[str, Any] | None:
    """Look up a QA doc by its qid."""
    for doc in _metadata:
        if doc.get("type") == "qa" and doc.get("qid") == qid:
            return dict(doc)
    return None
