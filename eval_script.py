"""
eval_script.py
--------------
BIS Standards Recommendation Engine – Evaluation Script

Computes:
  - Hit Rate @3  : % of queries where the correct IS code appears in top 3
  - MRR @5       : Mean Reciprocal Rank across top 5 results
  - Avg Latency  : Mean latency_seconds across all queries

Usage:
    python eval_script.py --results data/results.json

Optional:
    python eval_script.py --results data/results.json --verbose

Expected results JSON schema (output of inference.py):
    [
      {
        "id": "PUB-01",
        "query": "...",
        "expected_standards": ["IS 269: 1989"],
        "retrieved_standards": ["IS 269: 1989", "IS 8112: 1989", ...],
        "latency_seconds": 0.234
      },
      ...
    ]

Exit codes:
    0 – evaluation completed successfully
    1 – results file not found or malformed JSON
    2 – critical key missing in results (would score zero in competition)
"""

from __future__ import annotations

import argparse
import json
import re
import sys


# ── Normalisation ──────────────────────────────────────────────────────────────

def _normalise(code: str) -> str:
    """
    Normalise an IS code for comparison.

    Strips all spaces and lowercases.
      "IS 269: 1989"  →  "is269:1989"
      "IS269:1989"    →  "is269:1989"
    """
    return re.sub(r"\s+", "", code).lower()


# ── Per-query metrics ──────────────────────────────────────────────────────────

def hit_at_k(expected: list[str], retrieved: list[str], k: int) -> int:
    """
    Returns 1 if any expected IS code appears in the top-k retrieved, else 0.
    """
    expected_norm  = {_normalise(c) for c in expected}
    retrieved_top_k = [_normalise(c) for c in retrieved[:k]]
    return int(bool(expected_norm & set(retrieved_top_k)))


def reciprocal_rank(expected: list[str], retrieved: list[str], k: int) -> float:
    """
    Returns 1/rank of the first expected IS code found in top-k retrieved.
    Returns 0.0 if no match found within top-k.
    """
    expected_norm = {_normalise(c) for c in expected}
    for rank, code in enumerate(retrieved[:k], start=1):
        if _normalise(code) in expected_norm:
            return 1.0 / rank
    return 0.0


# ── Validation ─────────────────────────────────────────────────────────────────

REQUIRED_KEYS = {"id", "retrieved_standards", "latency_seconds"}

def validate_results(results: list[dict]) -> list[str]:
    """
    Check for missing / wrong-type fields that would crash the eval.

    Returns:
        List of error message strings (empty list = no errors).
    """
    errors: list[str] = []
    for i, item in enumerate(results):
        item_id = item.get("id", f"item[{i}]")

        for key in REQUIRED_KEYS:
            if key not in item:
                errors.append(f"[{item_id}] Missing required key: '{key}'")

        if "retrieved_standards" in item:
            rs = item["retrieved_standards"]
            if not isinstance(rs, list):
                errors.append(
                    f"[{item_id}] 'retrieved_standards' must be a list, "
                    f"got {type(rs).__name__}"
                )

        if "latency_seconds" in item:
            lat = item["latency_seconds"]
            if not isinstance(lat, (int, float)):
                errors.append(
                    f"[{item_id}] 'latency_seconds' must be a number, "
                    f"got {type(lat).__name__}"
                )

    return errors


# ── Main evaluation ────────────────────────────────────────────────────────────

def evaluate(results: list[dict], verbose: bool = False) -> dict:
    """
    Compute Hit Rate @3, MRR @5, and average latency.

    Args:
        results: List of result dicts (output of inference.py).
        verbose: If True, print per-query breakdown.

    Returns:
        Dict with keys: hit_rate_at_3, mrr_at_5, avg_latency, n_queries,
        n_hits_at_3, n_with_expected.
    """
    n_queries         = len(results)
    total_hit_at_3    = 0
    total_mrr_at_5    = 0.0
    total_latency     = 0.0
    n_with_expected   = 0

    if verbose:
        header = f"{'ID':<12} {'Hit@3':>6} {'MRR@5':>7} {'Latency':>9}  Retrieved Top-3"
        print(header)
        print("─" * len(header))

    for item in results:
        item_id    = item.get("id", "?")
        expected   = item.get("expected_standards", [])
        retrieved  = item.get("retrieved_standards", [])
        latency    = float(item.get("latency_seconds", 0.0))

        total_latency += latency

        # Only compute accuracy metrics when ground truth is available
        if expected:
            n_with_expected += 1
            h3  = hit_at_k(expected, retrieved, k=3)
            rr5 = reciprocal_rank(expected, retrieved, k=5)
            total_hit_at_3 += h3
            total_mrr_at_5 += rr5
        else:
            h3  = None
            rr5 = None

        if verbose:
            h3_str  = f"{h3:>6}"  if h3  is not None else f"{'N/A':>6}"
            rr5_str = f"{rr5:>7.4f}" if rr5 is not None else f"{'N/A':>7}"
            top3_str = ", ".join(retrieved[:3]) if retrieved else "(empty)"
            print(f"{item_id:<12} {h3_str} {rr5_str} {latency:>8.3f}s  {top3_str}")

    avg_latency = total_latency / n_queries if n_queries else 0.0

    if n_with_expected > 0:
        hit_rate_at_3 = total_hit_at_3 / n_with_expected * 100
        mrr_at_5      = total_mrr_at_5 / n_with_expected
    else:
        hit_rate_at_3 = None
        mrr_at_5      = None

    return {
        "hit_rate_at_3":   hit_rate_at_3,
        "mrr_at_5":        mrr_at_5,
        "avg_latency":     avg_latency,
        "n_queries":       n_queries,
        "n_hits_at_3":     total_hit_at_3,
        "n_with_expected": n_with_expected,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BIS Hackathon Evaluation Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--results",
        required=True,
        help="Path to results JSON (output of inference.py)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print per-query breakdown",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Load results ───────────────────────────────────────────────────────────
    if not __import__("os").path.exists(args.results):
        print(f"ERROR: Results file not found: {args.results}")
        sys.exit(1)

    try:
        with open(args.results, encoding="utf-8") as fh:
            results = json.load(fh)
    except json.JSONDecodeError as exc:
        print(f"ERROR: Invalid JSON in {args.results}: {exc}")
        sys.exit(1)

    if not isinstance(results, list):
        print("ERROR: Results JSON must be a list of objects.")
        sys.exit(1)

    # ── Validate schema ────────────────────────────────────────────────────────
    errors = validate_results(results)
    if errors:
        print("\n⚠️  SCHEMA ERRORS DETECTED – these would crash the competition eval:\n")
        for err in errors:
            print(f"  • {err}")
        print(
            "\nFix the above errors before submitting. "
            "Missing keys → score of ZERO on automated metrics.\n"
        )
        sys.exit(2)

    # ── Run evaluation ─────────────────────────────────────────────────────────
    if args.verbose:
        print()

    metrics = evaluate(results, verbose=args.verbose)

    # ── Print summary ──────────────────────────────────────────────────────────
    print()
    print("=" * 48)
    print("  BIS HACKATHON EVALUATION RESULTS")
    print("=" * 48)
    print(f"  Total Queries Evaluated : {metrics['n_queries']}")
    print(f"  Queries with Ground Truth: {metrics['n_with_expected']}")
    print()

    if metrics["hit_rate_at_3"] is not None:
        hr_status  = "✅" if metrics["hit_rate_at_3"] >= 80.0 else "❌"
        mrr_status = "✅" if metrics["mrr_at_5"]      >= 0.7  else "❌"
        lat_status = "✅" if metrics["avg_latency"]   <  5.0  else "❌"

        print(
            f"  Hit Rate @3             : "
            f"{metrics['hit_rate_at_3']:>6.2f}%  "
            f"(Target: >80%)   {hr_status}"
        )
        print(
            f"  MRR @5                  : "
            f"{metrics['mrr_at_5']:>8.4f}  "
            f"(Target: >0.7)   {mrr_status}"
        )
    else:
        print("  Hit Rate @3             : N/A (no expected_standards in input)")
        print("  MRR @5                  : N/A")
        lat_status = "✅" if metrics["avg_latency"] < 5.0 else "❌"

    print(
        f"  Avg Latency             : "
        f"{metrics['avg_latency']:>6.3f}s   "
        f"(Target: <5s)    {lat_status}"
    )
    print("=" * 48)
    print()


if __name__ == "__main__":
    main()
