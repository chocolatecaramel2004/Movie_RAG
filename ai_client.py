"""
OpenAI API client for chat completions and embeddings.

Models used:
  Chat:      gpt-4o-mini
  Embedding: text-embedding-3-small
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

from openai import OpenAI, AuthenticationError, RateLimitError
import httpx

logger = logging.getLogger(__name__)

# gpt-4o-mini: cost-effective chat model
CHAT_MODEL = "gpt-4o-mini"
# text-embedding-3-small: 1536-dim, cheapest OpenAI embedding model
EMBED_MODEL = "text-embedding-3-small"
EMBED_BATCH_SIZE = 100  # texts per embedding API call

# Retry settings
MAX_RETRIES = 5
BASE_RETRY_DELAY = 5.0    # seconds
MAX_RETRY_DELAY = 60.0


class AIClient:
    """Chat client backed by OpenAI."""

    def __init__(self, api_key: str, proxy: str | None = None) -> None:
        if not api_key:
            raise ValueError("OpenAI API key must not be empty.")
        # Always clear system proxy env vars to avoid stale/broken settings.
        # We manage proxy explicitly via httpx if needed.
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                  "http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(k, None)

        if proxy:
            # Ensure scheme is present (e.g. user typed "127.0.0.1:10090")
            if not proxy.startswith(("http://", "https://", "socks5://")):
                proxy = "http://" + proxy
            # Pass proxy directly to httpx transport; bypasses env-var conflicts.
            http_client = httpx.Client(proxy=proxy)
            self._client = OpenAI(api_key=api_key, http_client=http_client)
            logger.info("OpenAI client initialised with proxy: %s", proxy)
        else:
            os.environ.setdefault("NO_PROXY", "*")
            self._client = OpenAI(api_key=api_key)

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """
        Send a chat completion and return the assistant reply text.
        Messages use the standard OpenAI format (system/user/assistant roles).
        Applies rate-limit-aware retry for free-tier compatibility (3 RPM).
        """
        for attempt in range(MAX_RETRIES):
            try:
                response = self._client.chat.completions.create(
                    model=CHAT_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return response.choices[0].message.content or ""
            except RateLimitError as exc:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        "OpenAI 请求频率超限，请稍后再试。"
                    ) from exc
                wait = min(BASE_RETRY_DELAY * (attempt + 1), MAX_RETRY_DELAY)
                logger.warning(
                    "Chat rate limited (attempt %d/%d), waiting %.0fs…",
                    attempt + 1, MAX_RETRIES, wait,
                )
                time.sleep(wait)
            except AuthenticationError as exc:
                raise RuntimeError(
                    "OpenAI API Key 无效，请检查并更新设置。"
                ) from exc
            except Exception as exc:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        f"Chat API failed after {MAX_RETRIES} retries: {exc}"
                    ) from exc
                logger.warning("Chat attempt %d failed: %s", attempt + 1, exc)
                time.sleep(2.0 * (2 ** attempt))
        return ""

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts using text-embedding-3-small.
        Batches automatically to stay within API size limits.
        Returns a list of float vectors in input order.
        """
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            all_vectors.extend(self._embed_batch(batch))
            if i + EMBED_BATCH_SIZE < len(texts):
                time.sleep(0.3)  # brief pause between batches
        return all_vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch with retries."""
        for attempt in range(MAX_RETRIES):
            try:
                response = self._client.embeddings.create(
                    model=EMBED_MODEL,
                    input=texts,
                )
                sorted_data = sorted(response.data, key=lambda d: d.index)
                return [d.embedding for d in sorted_data]
            except RateLimitError as exc:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        "OpenAI Embedding API 频率超限，请稍后重试。"
                    ) from exc
                wait = min(BASE_RETRY_DELAY * (attempt + 1), MAX_RETRY_DELAY)
                logger.warning("Embed rate limited (attempt %d/%d), waiting %.0fs…",
                               attempt + 1, MAX_RETRIES, wait)
                time.sleep(wait)
            except Exception as exc:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        f"Embedding API failed after {MAX_RETRIES} retries: {exc}"
                    ) from exc
                logger.warning("Embed attempt %d failed: %s", attempt + 1, exc)
                time.sleep(2.0 * (2 ** attempt))
        return []

    def embed_single(self, text: str) -> list[float]:
        """Embed a single string and return its vector."""
        return self._embed_batch([text])[0]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @classmethod
    def validate_key(cls, api_key: str, proxy: str | None = None) -> bool:
        """
        Verify the key with a minimal 1-token call.
        Returns True on success or rate-limit (429 = key is valid).
        Returns False on auth errors or bad key format.
        """
        if not api_key or not api_key.startswith("sk-"):
            return False
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                  "http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(k, None)
        try:
            if proxy:
                if not proxy.startswith(("http://", "https://", "socks5://")):
                    proxy = "http://" + proxy
                http_client = httpx.Client(proxy=proxy)
                client = OpenAI(api_key=api_key, http_client=http_client)
            else:
                os.environ.setdefault("NO_PROXY", "*")
                client = OpenAI(api_key=api_key)
            client.chat.completions.create(
                model=CHAT_MODEL,
                max_tokens=1,
                messages=[{"role": "user", "content": "hi"}],
            )
            return True
        except AuthenticationError:
            return False
        except RateLimitError:
            # Rate-limited but key is valid
            return True
        except Exception as exc:
            msg = str(exc).lower()
            if "401" in msg or "invalid" in msg or "incorrect" in msg:
                return False
            # Network / transient error — assume key is fine
            return True

