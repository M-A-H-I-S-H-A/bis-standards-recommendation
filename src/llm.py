"""
src/llm.py
----------
LLM integration layer for BIS Standards re-ranking and rationale generation.

Responsibilities:
  1. Build structured prompts that inject retrieved chunk context
  2. Call the LLM (OpenAI GPT-3.5-turbo / GPT-4)
  3. Parse the structured JSON response
  4. Validate returned IS codes against a known whitelist (anti-hallucination)
  5. Fall back gracefully to retriever order on any failure

The LLM is used ONLY for re-ranking the top-K retrieved standards.
It is NEVER allowed to introduce IS codes not present in the retrieved context.

Setup:
    export OPENAI_API_KEY="sk-..."

Usage:
    from src.llm import LLMReranker
    reranker = LLMReranker()
    ranked_codes = reranker.rerank(query, retrieved_chunks)
"""

from __future__ import annotations

import json
import os
import re


# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a BIS (Bureau of Indian Standards) compliance expert specialising in Indian building materials standards.

Your task is to recommend the most relevant BIS standards for a given product description, using ONLY the standard summaries provided in the context below.

STRICT RULES:
1. Only recommend IS codes that appear in the PROVIDED CONTEXT. Do NOT recall IS codes from memory.
2. Rank standards from most relevant to least relevant.
3. Return between 3 and 5 standards.
4. Respond ONLY in the exact JSON format specified. No preamble, no explanation outside the JSON.
5. If fewer than 3 standards in the context are relevant, return only the relevant ones.
"""


# ── Prompt builder ─────────────────────────────────────────────────────────────

def build_user_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    """
    Build the user-facing prompt for LLM re-ranking.

    Injects each retrieved chunk as numbered context, then asks for
    a JSON response with ranked recommendations and rationale.

    Args:
        query:            The original product description query.
        retrieved_chunks: List of dicts with keys: is_code, title, content, score.

    Returns:
        Formatted prompt string.
    """
    context_parts: list[str] = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        title_line = f"Title: {chunk['title']}\n" if chunk.get("title") else ""
        # Truncate long content to stay within context window
        content_preview = chunk["content"][:800]
        if len(chunk["content"]) > 800:
            content_preview += "..."
        context_parts.append(
            f"--- Standard {i} ---\n"
            f"IS Code: {chunk['is_code']}\n"
            f"{title_line}"
            f"Content: {content_preview}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""PRODUCT DESCRIPTION:
{query}

AVAILABLE STANDARDS (from BIS SP 21 dataset – use ONLY these):
{context}

TASK:
Based ONLY on the standards listed above, identify the top 3–5 most relevant BIS standards for this product description.

Respond with a JSON object in this EXACT format:
{{
  "recommendations": [
    {{
      "is_code": "IS XXX: YYYY",
      "reason": "Brief explanation (1-2 sentences) of why this standard applies."
    }}
  ]
}}

Return ONLY the JSON. No text before or after."""

    return prompt


# ── Response parser ────────────────────────────────────────────────────────────

def _parse_llm_response(raw: str) -> list[dict]:
    """
    Parse the LLM's JSON response into a list of recommendation dicts.

    Handles:
      - Clean JSON responses
      - JSON wrapped in ```json ... ``` fences
      - Partial / malformed JSON (raises ValueError)

    Returns:
        List of dicts with keys: is_code, reason.
    """
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("```").strip()

    data = json.loads(cleaned)  # raises json.JSONDecodeError on failure

    if "recommendations" not in data:
        raise ValueError("LLM response missing 'recommendations' key.")

    recommendations = data["recommendations"]
    if not isinstance(recommendations, list):
        raise ValueError("'recommendations' must be a list.")

    return recommendations


# ── Hallucination validator ────────────────────────────────────────────────────

def validate_recommendations(
    recommended: list[str],
    known_codes: list[str],
) -> list[str]:
    """
    Remove any IS codes from *recommended* that are not in *known_codes*.

    Comparison is normalised (lowercase, spaces stripped) so minor formatting
    differences do not cause false rejections.

    Args:
        recommended: List of IS code strings returned by the LLM.
        known_codes: Whitelist of IS codes present in the dataset.

    Returns:
        Filtered list containing only valid IS codes, preserving rank order.
    """
    def _normalise(code: str) -> str:
        return re.sub(r"\s+", "", code).lower()

    known_normalised = {_normalise(c) for c in known_codes}
    valid: list[str] = []

    for code in recommended:
        if _normalise(code) in known_normalised:
            valid.append(code)
        else:
            print(f"[llm] WARNING: Removed hallucinated IS code: '{code}'")

    return valid


# ── Main reranker class ────────────────────────────────────────────────────────

class LLMReranker:
    """
    Wraps the OpenAI API call for BIS standard re-ranking.

    The client is lazily initialised so importing this module does not
    require the openai package to be installed in retrieval-only mode.
    """

    def __init__(
        self,
        model:       str   = "gpt-3.5-turbo",
        temperature: float = 0.0,
        max_tokens:  int   = 700,
        api_key:     str | None = None,
    ) -> None:
        self.model       = model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self._api_key    = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._client     = None

    @property
    def client(self):
        """Lazily create the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "openai package not installed. Run: pip install openai"
                ) from exc
            if not self._api_key:
                raise EnvironmentError(
                    "OPENAI_API_KEY not set. "
                    "Export it or pass api_key= to LLMReranker()."
                )
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def rerank(
        self,
        query:            str,
        retrieved_chunks: list[dict],
        fallback_top_k:   int = 5,
    ) -> list[str]:
        """
        Use the LLM to re-rank *retrieved_chunks* for *query*.

        The LLM selects and ranks the most relevant standards from the
        retrieved context. Returned IS codes are validated against the
        retrieved set to prevent hallucination.

        Args:
            query:             Product description.
            retrieved_chunks:  Top-K chunks from the retriever.
            fallback_top_k:    Number of results to return on LLM failure.

        Returns:
            Ordered list of IS code strings (most relevant first).
        """
        if not retrieved_chunks:
            return []

        # Build whitelist from retrieved context only
        context_codes = [c["is_code"] for c in retrieved_chunks]

        prompt = build_user_prompt(query, retrieved_chunks)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            raw = response.choices[0].message.content.strip()
            print(f"[llm] Raw response (first 200 chars): {raw[:200]}")

        except Exception as exc:
            print(f"[llm] API call failed: {exc}. Falling back to retriever order.")
            return context_codes[:fallback_top_k]

        # Parse the response
        try:
            recs = _parse_llm_response(raw)
        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            print(f"[llm] Parse error: {exc}. Falling back to retriever order.")
            return context_codes[:fallback_top_k]

        # Extract IS codes in ranked order
        ranked_codes = []
        for rec in recs:
            code = rec.get("is_code", "").strip()
            if code:
                ranked_codes.append(code)

        if not ranked_codes:
            print("[llm] No IS codes extracted from response. Using retriever order.")
            return context_codes[:fallback_top_k]

        # Anti-hallucination: restrict to codes actually in the retrieved context
        validated = validate_recommendations(ranked_codes, context_codes)

        # If all were hallucinated, fall back
        if not validated:
            print("[llm] All LLM recommendations were invalid. Using retriever order.")
            return context_codes[:fallback_top_k]

        # Pad with next-best retriever results if fewer than 5
        seen = set(validated)
        for code in context_codes:
            if len(validated) >= fallback_top_k:
                break
            if code not in seen:
                validated.append(code)
                seen.add(code)

        return validated[:fallback_top_k]


# ── Convenience function ───────────────────────────────────────────────────────

def call_llm(
    query:            str,
    retrieved_chunks: list[dict],
    model:            str = "gpt-3.5-turbo",
) -> list[str]:
    """
    Module-level convenience wrapper around LLMReranker.rerank().

    Used by inference.py for a simple one-call interface.
    """
    reranker = LLMReranker(model=model)
    return reranker.rerank(query, retrieved_chunks)
