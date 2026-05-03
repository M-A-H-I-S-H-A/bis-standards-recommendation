"""
src/pipeline.py
---------------
End-to-end RAG pipeline orchestration for BIS Standards Recommendation.

Supports retrieval modes passed directly through to Retriever:
  mode="faiss"   – pure FAISS cosine search (default)
  mode="hybrid"  – FAISS + BM25 via RRF
  mode="expand"  – multi-variant query expansion + FAISS + RRF

LLM re-ranking is optional (requires OPENAI_API_KEY).

Usage:
    from src.pipeline import RAGPipeline

    pipeline = RAGPipeline(mode="faiss")
    pipeline.load()
    result = pipeline.run("We manufacture 33 Grade OPC cement.")
    # {
    #   "retrieved_standards": ["IS 269: 1989", ...],
    #   "latency_seconds": 0.04,
    #   "mode": "faiss",
    #   "details": [{"is_code": ..., "title": ..., "content": ..., "score": ...}]
    # }
"""

from __future__ import annotations

import time

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR  = "data/index"
DEFAULT_TOP_K      = 5
LLM_FETCH_K        = 10   # retrieve more when LLM will re-rank


class RAGPipeline:
    """Stateful end-to-end pipeline. Load once, run many queries."""

    def __init__(
        self,
        mode:       str  = "faiss",
        index_dir:  str  = DEFAULT_INDEX_DIR,
        model_name: str  = DEFAULT_MODEL_NAME,
        top_k:      int  = DEFAULT_TOP_K,
        use_llm:    bool = False,
        llm_model:  str  = "gpt-3.5-turbo",
        use_expansion: bool = False,
    ) -> None:
        self.mode       = self._normalise_mode(mode, use_expansion)
        self.index_dir  = index_dir
        self.model_name = model_name
        self.top_k      = top_k
        self.use_llm    = use_llm
        self.llm_model  = llm_model

        self._retriever = None
        self._reranker  = None
        self._loaded    = False

    @staticmethod
    def _normalise_mode(mode, use_expansion: bool) -> str:
        """Accept string or PipelineMode enum; map legacy enum values to new strings."""
        _LEGACY_MAP = {
            "retrieval_only": "faiss",
            "hybrid_only":    "hybrid",
            "hybrid_llm":     "hybrid",
            "llm_rerank":     "faiss",
            "expanded_only":  "expand",
            "expanded_llm":   "expand",
        }
        m = str(mode.value) if hasattr(mode, "value") else str(mode)
        mapped = _LEGACY_MAP.get(m, m)
        if use_expansion and mapped == "faiss":
            mapped = "expand"
        return mapped

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self) -> "RAGPipeline":
        from src.retriever import Retriever

        print(f"[pipeline] Initialising  mode={self.mode}")
        self._retriever = Retriever(
            index_dir=self.index_dir,
            model_name=self.model_name,
        )
        self._retriever.load()

        if self.use_llm:
            from src.llm import LLMReranker
            self._reranker = LLMReranker(model=self.llm_model)
            try:
                _ = self._reranker.client
                print(f"[pipeline] LLM ready  model={self.llm_model}")
            except Exception as exc:
                print(f"[pipeline] LLM unavailable ({exc}) — using retrieval only.")
                self._reranker = None

        self._loaded = True
        print("[pipeline] Ready.")
        return self

    def _check_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("Call pipeline.load() first.")

    # ------------------------------------------------------------------
    # Single query
    # ------------------------------------------------------------------

    def run(self, query: str) -> dict:
        """
        Run the full pipeline for one query.

        Returns dict with:
            retrieved_standards  – list[str]  IS codes, ranked
            latency_seconds      – float
            mode                 – str
            details              – list[dict] {is_code, title, content, score}
        """
        self._check_loaded()
        t0 = time.perf_counter()

        fetch_k = LLM_FETCH_K if (self.use_llm and self._reranker) else self.top_k
        details = self._retriever.retrieve_with_details(
            query, top_k=fetch_k, mode=self.mode
        )

        if self.use_llm and self._reranker:
            ranked_codes = self._reranker.rerank(
                query, details, fallback_top_k=self.top_k
            )
        else:
            ranked_codes = [r["is_code"] for r in details[: self.top_k]]

        latency = round(time.perf_counter() - t0, 4)

        # Align details with final ranked order
        code_to_detail = {r["is_code"]: r for r in details}
        ranked_details = [
            code_to_detail.get(code, {"is_code": code, "title": "", "content": "", "score": 0.0})
            for code in ranked_codes
        ]

        return {
            "retrieved_standards": ranked_codes,
            "latency_seconds":     latency,
            "mode":                self.mode,
            "details":             ranked_details,
        }

    # ------------------------------------------------------------------
    # Batch
    # ------------------------------------------------------------------

    def run_batch(self, queries: list[dict]) -> list[dict]:
        """
        Process a list of query dicts from the input JSON.
        Returns results in the exact hackathon output schema.
        """
        self._check_loaded()
        results = []

        for item in queries:
            qid      = item.get("id", "UNKNOWN")
            query    = item.get("query", "")
            expected = item.get("expected_standards", [])

            print(f"  [{qid}] Processing…")

            if not query:
                results.append({
                    "id": qid, "query": query,
                    "expected_standards": expected,
                    "retrieved_standards": [],
                    "latency_seconds": 0.0,
                })
                continue

            out = self.run(query)
            top1 = out["retrieved_standards"][0] if out["retrieved_standards"] else "N/A"
            print(f"  [{qid}]  {out['latency_seconds']:.4f}s  mode={out['mode']}  top1={top1}")

            results.append({
                "id":                   qid,
                "query":                query,
                "expected_standards":   expected,
                "retrieved_standards":  out["retrieved_standards"],
                "latency_seconds":      out["latency_seconds"],
            })

        return results


# ------------------------------------------------------------------
# Factory  (used by inference.py)
# ------------------------------------------------------------------

def create_pipeline(
    use_llm:       bool = False,
    use_hybrid:    bool = False,
    use_expansion: bool = False,
    **kwargs,
) -> RAGPipeline:
    """
    Simple factory used by inference.py.
    Maps flag combinations to a mode string.
    """
    if use_hybrid:
        mode = "hybrid"
    elif use_expansion:
        mode = "expand"
    else:
        mode = "faiss"

    return RAGPipeline(
        mode=mode,
        use_llm=use_llm,
        **kwargs,
    ).load()


# ------------------------------------------------------------------
# Legacy enum shim  (keeps old imports working)
# ------------------------------------------------------------------

class PipelineMode:
    RETRIEVAL_ONLY = "faiss"
    HYBRID_ONLY    = "hybrid"
    HYBRID_LLM     = "hybrid"
    LLM_RERANK     = "faiss"
    EXPANDED_ONLY  = "expand"
    EXPANDED_LLM   = "expand"

    def __init__(self, value: str) -> None:
        _MAP = {
            "retrieval_only": "faiss",
            "hybrid_only":    "hybrid",
            "hybrid_llm":     "hybrid",
            "llm_rerank":     "faiss",
            "expanded_only":  "expand",
            "expanded_llm":   "expand",
            "faiss":          "faiss",
            "hybrid":         "hybrid",
            "expand":         "expand",
        }
        self.value = _MAP.get(value, value)

    def __eq__(self, other):
        if isinstance(other, str):
            return self.value == other
        if isinstance(other, PipelineMode):
            return self.value == other.value
        return False

    def __str__(self):
        return self.value