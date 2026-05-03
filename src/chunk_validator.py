"""
src/chunk_validator.py
----------------------
Post-chunking quality assurance for BIS SP 21 chunks.

Performs the checks recommended in Section 15.3 of the implementation guide:
  - Detect chunks that are too small (likely incomplete)
  - Detect chunks that are too large (possibly merged multiple standards)
  - Detect duplicate IS codes
  - Detect multi-part standard pairs (IS 2185 Part 1 vs Part 2) and verify
    each part is a separate chunk
  - Flag chunks whose content does not contain their own IS code
  - Generate a QA report

Usage:
    from src.chunk_validator import validate_chunks, repair_chunks
    report = validate_chunks(chunks)
    if report["issues"]:
        chunks = repair_chunks(chunks)
"""

from __future__ import annotations

import re
from collections import Counter


# ── Thresholds ─────────────────────────────────────────────────────────────────
MIN_CHARS         = 80       # Chunks shorter than this are probably incomplete
MAX_CHARS         = 8_000    # Chunks longer than this may be merged entries
EXPECTED_MIN      = 50       # Minimum expected chunk count for full SP 21


# ── Validation ─────────────────────────────────────────────────────────────────

def validate_chunks(chunks: list[dict]) -> dict:
    """
    Run full quality checks on the chunk list.

    Args:
        chunks: Output of src.chunker.chunk_by_standard().

    Returns:
        Report dict with keys:
          total         – total chunk count
          issues        – list of issue strings
          warnings      – list of non-fatal warning strings
          duplicates    – list of duplicate IS codes
          tiny_chunks   – list of is_codes with < MIN_CHARS content
          giant_chunks  – list of is_codes with > MAX_CHARS content
          orphan_parts  – IS codes where only some parts are present
          ok            – bool, True if no issues
    """
    issues:   list[str] = []
    warnings: list[str] = []

    # ── 1. Count check ─────────────────────────────────────────────────────────
    n = len(chunks)
    if n == 0:
        issues.append("CRITICAL: Zero chunks produced. Pipeline failed upstream.")
        return {"total": 0, "issues": issues, "warnings": warnings,
                "duplicates": [], "tiny_chunks": [], "giant_chunks": [],
                "orphan_parts": [], "ok": False}

    if n < EXPECTED_MIN:
        warnings.append(
            f"Only {n} chunks found (expected ≥ {EXPECTED_MIN} for full SP 21). "
            "Chunking regex may not match your PDF's IS code format."
        )

    # ── 2. Duplicate IS codes ──────────────────────────────────────────────────
    code_counts = Counter(c["is_code"] for c in chunks)
    duplicates  = [code for code, cnt in code_counts.items() if cnt > 1]
    if duplicates:
        issues.append(
            f"{len(duplicates)} duplicate IS code(s) detected: "
            + ", ".join(duplicates[:5])
            + ("…" if len(duplicates) > 5 else "")
        )

    # ── 3. Tiny chunks ─────────────────────────────────────────────────────────
    tiny = [c["is_code"] for c in chunks if c["char_count"] < MIN_CHARS]
    if tiny:
        warnings.append(
            f"{len(tiny)} chunk(s) have < {MIN_CHARS} chars (likely incomplete): "
            + ", ".join(tiny[:5])
        )

    # ── 4. Giant chunks ────────────────────────────────────────────────────────
    giant = [c["is_code"] for c in chunks if c["char_count"] > MAX_CHARS]
    if giant:
        warnings.append(
            f"{len(giant)} chunk(s) have > {MAX_CHARS} chars (possibly merged): "
            + ", ".join(giant[:5])
        )

    # ── 5. Self-reference check ────────────────────────────────────────────────
    # Each chunk should contain its own IS code somewhere in content
    missing_self_ref = []
    for c in chunks:
        # Normalise both for comparison
        norm_code    = re.sub(r"\s+", "", c["is_code"]).lower()
        norm_content = re.sub(r"\s+", "", c["content"]).lower()
        if norm_code not in norm_content:
            missing_self_ref.append(c["is_code"])
    if missing_self_ref:
        warnings.append(
            f"{len(missing_self_ref)} chunk(s) do not contain their own IS code "
            f"in content (check boundary detection): "
            + ", ".join(missing_self_ref[:5])
        )

    # ── 6. Multi-part standard completeness ────────────────────────────────────
    # Detect IS codes that have (Part N) and check if all referenced parts exist
    part_pattern = re.compile(r"(IS\s+\d+)\s*\(Part\s*(\d+)\)", re.IGNORECASE)
    part_map: dict[str, set[int]] = {}
    for c in chunks:
        m = part_pattern.search(c["is_code"])
        if m:
            base, part_num = m.group(1).upper().replace(" ", ""), int(m.group(2))
            part_map.setdefault(base, set()).add(part_num)

    orphan_parts: list[str] = []
    for base, parts in part_map.items():
        if len(parts) == 1:
            orphan_parts.append(f"{base} Part {list(parts)[0]}")

    if orphan_parts:
        warnings.append(
            f"{len(orphan_parts)} multi-part standard(s) have only one part indexed "
            f"(check if other parts exist in the PDF): "
            + ", ".join(orphan_parts[:5])
        )

    # ── 7. Title completeness ──────────────────────────────────────────────────
    no_title = [c["is_code"] for c in chunks if not c.get("title")]
    if no_title:
        warnings.append(
            f"{len(no_title)} chunk(s) have no title extracted. "
            "Retrieval quality may be slightly reduced."
        )

    ok = len(issues) == 0
    return {
        "total":        n,
        "issues":       issues,
        "warnings":     warnings,
        "duplicates":   duplicates,
        "tiny_chunks":  tiny,
        "giant_chunks": giant,
        "orphan_parts": orphan_parts,
        "ok":           ok,
    }


def print_report(report: dict) -> None:
    """Pretty-print the validation report to stdout."""
    print(f"\n{'='*55}")
    print(f"  CHUNK VALIDATION REPORT")
    print(f"{'='*55}")
    print(f"  Total chunks   : {report['total']}")
    print(f"  Status         : {'✅ OK' if report['ok'] else '❌ ISSUES FOUND'}")

    if report["issues"]:
        print(f"\n  ❌ ISSUES ({len(report['issues'])}):")
        for issue in report["issues"]:
            print(f"     • {issue}")

    if report["warnings"]:
        print(f"\n  ⚠️  WARNINGS ({len(report['warnings'])}):")
        for w in report["warnings"]:
            print(f"     • {w}")

    if report["ok"] and not report["warnings"]:
        print("\n  All checks passed. Chunks look healthy.")
    print(f"{'='*55}\n")


# ── Repair ─────────────────────────────────────────────────────────────────────

def repair_chunks(chunks: list[dict]) -> list[dict]:
    """
    Apply automatic repairs to common chunk issues.

    Current repairs:
      - Remove exact-duplicate IS codes (keep first occurrence)
      - Drop chunks with zero content

    Args:
        chunks: Original chunk list.

    Returns:
        Repaired chunk list.
    """
    seen_codes: set[str] = set()
    repaired:   list[dict] = []
    removed = 0

    for chunk in chunks:
        code = chunk["is_code"]

        if not chunk.get("content", "").strip():
            print(f"[chunk_validator] Dropped empty chunk: {code}")
            removed += 1
            continue

        if code in seen_codes:
            print(f"[chunk_validator] Dropped duplicate: {code}")
            removed += 1
            continue

        seen_codes.add(code)
        repaired.append(chunk)

    if removed:
        print(f"[chunk_validator] Repair complete: removed {removed} chunks. "
              f"{len(repaired)} remain.")
    else:
        print("[chunk_validator] No repairs needed.")

    return repaired


# ── CLI helper ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Validate BIS SP 21 chunks")
    parser.add_argument("--chunks",  default="data/chunks.json", help="Chunks JSON file")
    parser.add_argument("--repair",  action="store_true",         help="Apply auto-repair")
    parser.add_argument("--out",     default=None,                help="Repaired output path")
    args = parser.parse_args()

    with open(args.chunks, encoding="utf-8") as fh:
        chunks = json.load(fh)

    report = validate_chunks(chunks)
    print_report(report)

    if args.repair:
        repaired = repair_chunks(chunks)
        out_path = args.out or args.chunks.replace(".json", "_repaired.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(repaired, fh, indent=2, ensure_ascii=False)
        print(f"Repaired chunks saved to {out_path}")
