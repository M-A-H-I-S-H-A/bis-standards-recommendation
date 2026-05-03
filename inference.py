"""
inference.py
------------
BIS Standards Recommendation Engine – Inference Entry Point

Judges run:
    python inference.py --input input.json --output output.json

Optional upgrade flags (all backward-compatible):
    --mode faiss    pure FAISS cosine search  (default)
    --mode hybrid   FAISS + BM25 via RRF      (requires: pip install rank-bm25)
    --mode expand   multi-variant query expansion + FAISS + RRF
    --expand        alias for --mode expand
    --llm           add LLM re-ranking on top of any mode (requires OPENAI_API_KEY)

Demo output (printed to console only, JSON file is unchanged):
    ┌─ [PUB-01]  IS 269: 1989
    │  Reason : Covers 33 Grade Ordinary Portland Cement – chemical and...
    │  Latency: 0.041s  │  Mode: faiss
    └──────────────────────────────────────────────

Input JSON schema:
    [{"id": "PUB-01", "query": "...", "expected_standards": ["IS 269: 1989"]}, ...]

Output JSON schema (UNCHANGED):
    [{"id": "PUB-01", "query": "...", "expected_standards": [...],
      "retrieved_standards": ["IS 269: 1989", ...], "latency_seconds": 0.04}, ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_INDEX_DIR  = "data/index"
DEFAULT_TOP_K      = 5


# ------------------------------------------------------------------
# Feature 4: demo output  (console only, does NOT touch JSON)
# ------------------------------------------------------------------

def _extract_reason(query: str, content: str, max_chars: int = 120) -> str:
    """
    Extract a short, relevant explanation from chunk content.
    Strategy:
      1. Find the first sentence that contains a query keyword.
      2. Fall back to the first meaningful sentence.
    No LLM — fully deterministic.
    """
    # Clean up the content a bit
    text = re.sub(r"\s+", " ", content).strip()

    # Split into sentences (naive but good enough for BIS text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    if not sentences:
        return text[:max_chars]

    # Find keywords from query (words ≥4 chars)
    keywords = {w.lower() for w in re.findall(r"\b\w{4,}\b", query)}

    # Try to find a sentence that contains a query keyword
    for sent in sentences:
        sent_lower = sent.lower()
        if any(kw in sent_lower for kw in keywords):
            return sent[:max_chars] + ("…" if len(sent) > max_chars else "")

    # Fall back: second sentence (skip the IS code line itself)
    fallback = sentences[1] if len(sentences) > 1 else sentences[0]
    return fallback[:max_chars] + ("…" if len(fallback) > max_chars else "")


def _print_demo(qid: str, query: str, results: list[dict], latency: float, mode: str) -> None:
    """Print a clean, readable demo block for one query result."""
    SEP = "─" * 54

    if not results:
        print(f"┌─ [{qid}]  No results")
        print(f"└─{SEP}")
        return

    top = results[0]
    reason = _extract_reason(query, top.get("content", ""))

    print(f"┌─ [{qid}]  {top['is_code']}")
    if top.get("title"):
        print(f"│  Title  : {top['title'][:70]}")
    print(f"│  Reason : {reason}")
    print(f"│  Latency: {latency:.3f}s  │  Mode: {mode}")

    if len(results) > 1:
        others = "  ".join(r["is_code"] for r in results[1:])
        print(f"│  Others : {others}")

    print(f"└─{SEP}")


# ------------------------------------------------------------------
# Argument parsing
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BIS Standards RAG Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",     required=True,  help="Input JSON file")
    parser.add_argument("--output",    required=True,  help="Output JSON file")

    # Retrieval mode
    parser.add_argument(
        "--mode",
        default="faiss",
        choices=["faiss", "hybrid", "expand"],
        help="Retrieval mode: faiss (default) | hybrid | expand",
    )
    # Convenience alias
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Shortcut for --mode expand",
    )
    # LLM re-ranking
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM re-ranking (requires OPENAI_API_KEY)",
    )
    # Resource options
    parser.add_argument("--top-k",     type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--model",     default=DEFAULT_MODEL_NAME)
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    parser.add_argument("--llm-model", default="gpt-3.5-turbo")
    # Demo output toggle (on by default)
    parser.add_argument(
        "--no-demo",
        action="store_true",
        help="Suppress the per-query demo output (useful for batch/CI runs)",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # --expand overrides --mode
    mode = "expand" if args.expand else args.mode

    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    # --- Load pipeline once -------------------------------------------
    from src.pipeline import RAGPipeline

    print("[inference] Loading model and index…")
    t_init = time.perf_counter()
    try:
        pipeline = RAGPipeline(
            mode=mode,
            use_llm=args.llm,
            index_dir=args.index_dir,
            model_name=args.model,
            top_k=args.top_k,
            llm_model=args.llm_model,
        )
        pipeline.load()
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        print("Run:  python scripts/build_index.py --pdf data/bis_sp21.pdf")
        sys.exit(1)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)

    init_time = time.perf_counter() - t_init
    print(f"[inference] Ready in {init_time:.2f}s  (mode={mode})\n")

    # --- Read input ---------------------------------------------------
    with open(args.input, encoding="utf-8") as fh:
        queries: list[dict] = json.load(fh)

    if not isinstance(queries, list):
        print("ERROR: Input JSON must be a list.")
        sys.exit(1)

    print(f"[inference] {len(queries)} quer{'y' if len(queries) == 1 else 'ies'} to process\n")

    # --- Process each query ------------------------------------------
    results     = []
    latencies   = []

    for item in queries:
        qid      = item.get("id", "UNKNOWN")
        query    = item.get("query", "")
        expected = item.get("expected_standards", [])

        if not query:
            results.append({
                "id": qid, "query": query,
                "expected_standards": expected,
                "retrieved_standards": [],
                "latency_seconds": 0.0,
            })
            continue

        out = pipeline.run(query)

        # ── JSON output (exact schema, unchanged) ──────────────────────
        results.append({
            "id":                  qid,
            "query":               query,
            "expected_standards":  expected,
            "retrieved_standards": out["retrieved_standards"],
            "latency_seconds":     out["latency_seconds"],
        })
        latencies.append(out["latency_seconds"])

        # ── Console demo output (Feature 4) ───────────────────────────
        if not args.no_demo:
            _print_demo(
                qid, query,
                out.get("details", []),
                out["latency_seconds"],
                out["mode"],
            )

    # --- Write JSON output (format unchanged) -------------------------
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    # --- Final summary ------------------------------------------------
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"\n{'='*54}")
    print(f"  Results  → {args.output}")
    print(f"  Queries  : {len(results)}")
    print(f"  Avg lat  : {avg_lat:.4f}s")
    print(f"  Mode     : {mode}")
    print(f"{'='*54}")
    print(f"\nNext: python eval_script.py --results {args.output}\n")


if __name__ == "__main__":
    main()
