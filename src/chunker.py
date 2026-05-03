"""
src/chunker.py
--------------
Standard-boundary chunking for BIS SP 21 text.

Each IS code entry is extracted as a self-contained chunk with:
  - is_code  : normalised IS code string  (e.g. "IS 269: 1989")
  - title    : first non-empty line after the IS code header (best-effort)
  - content  : full text of the standard entry
  - char_count : length in characters

Chunking strategy: detect every line that starts with an IS code pattern,
then slice the text between consecutive IS code boundaries.

IS code pattern covers:
  IS 269: 1989
  IS 2185 (Part 2): 1983
  IS 1489 (Part 1): 1991
  IS 15388 (Part 1) (Section 2): 2003
"""

from __future__ import annotations

import json
import os
import re


# ── IS code regex ──────────────────────────────────────────────────────────────

# Matches an IS code at the start of a line (optionally preceded by whitespace).
#
# Groups:
#   \1 – the full raw IS code string  (e.g. "IS  269 :1989")
#
_IS_PATTERN = re.compile(
    r"(?m)^\s*"                                # start of line, optional spaces
    r"(IS\s+\d+"                               # "IS" + number
    r"(?:\s*\(Part\s*\d+\))?"                 # optional (Part N)
    r"(?:\s*\(Section\s*\d+\))?"              # optional (Section N)
    r"\s*:\s*\d{4})"                           # : YYYY
    r"\b",
    re.IGNORECASE,
)


# ── Normalisation ──────────────────────────────────────────────────────────────

def normalise_is_code(raw: str) -> str:
    """
    Normalise whitespace and colon placement in an IS code string.

    Examples:
      "IS  269 :1989"           → "IS 269: 1989"
      "IS 2185  (Part 2) :1983" → "IS 2185 (Part 2): 1983"
    """
    # Collapse internal whitespace to single space
    normalised = re.sub(r"\s+", " ", raw.strip())
    # Ensure exactly ": " before the year (handle ":1989" or " : 1989")
    normalised = re.sub(r"\s*:\s*", ": ", normalised)
    return normalised


# ── Boundary detection ─────────────────────────────────────────────────────────

def detect_is_boundaries(text: str) -> list[tuple[int, str]]:
    """
    Return a list of (char_offset, raw_is_code_string) for every IS code
    found at the start of a line in *text*.
    """
    return [(m.start(), m.group(1)) for m in _IS_PATTERN.finditer(text)]


# ── Title extraction ───────────────────────────────────────────────────────────

def _extract_title(chunk_text: str, is_code_line: str) -> str:
    """
    Extract the most likely title from a chunk.

    Strategy:
      1. Find the IS code line within the chunk.
      2. Look at the next 3 non-empty lines; the first one that:
         - is not another IS code
         - is shorter than 120 chars (likely a title, not body text)
         - does not look like a section header (all-caps, single word)
         is used as the title.
    """
    lines = chunk_text.split("\n")
    found_header = False
    title_candidates: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Detect the IS code header line
        if not found_header:
            if _IS_PATTERN.match(stripped):
                found_header = True
            continue
        # Lines after the IS code header
        if _IS_PATTERN.match(stripped):
            break  # Next IS code — stop
        title_candidates.append(stripped)
        if len(title_candidates) >= 3:
            break

    for candidate in title_candidates:
        if len(candidate) < 120:
            return candidate
    return ""


# ── Enrichment ─────────────────────────────────────────────────────────────────

def enrich_chunk(chunk: dict) -> str:
    """
    Build an enriched text representation for embedding.

    Prepending structured metadata gives the embedding model a dense
    semantic signal that improves retrieval precision.
    """
    header_parts = [
        f"Indian Standard: {chunk['is_code']}",
        "Category: Building Materials (BIS SP 21)",
    ]
    if chunk.get("title"):
        header_parts.insert(1, f"Title: {chunk['title']}")

    header = "\n".join(header_parts) + "\n---\n"
    return header + chunk["content"]


# ── Core chunker ───────────────────────────────────────────────────────────────

def chunk_by_standard(text: str) -> list[dict]:
    """
    Split the full cleaned BIS SP 21 text into one chunk per IS standard.

    Args:
        text: Cleaned text string from src.preprocess.clean_text().

    Returns:
        List of dicts, each with keys:
            is_code     (str)  – normalised IS code
            title       (str)  – extracted title (may be empty)
            content     (str)  – full text of the standard entry
            char_count  (int)  – length of content in characters

    Raises:
        ValueError: If no IS code boundaries are found (indicates a
                    pipeline problem upstream).
    """
    boundaries = detect_is_boundaries(text)

    if not boundaries:
        raise ValueError(
            "No IS code boundaries detected in the cleaned text. "
            "Check that PDF extraction and cleaning ran successfully "
            "and that the PDF is the correct BIS SP 21 document."
        )

    print(f"[chunker] Detected {len(boundaries)} IS code boundaries.")

    chunks: list[dict] = []
    for idx, (start_pos, raw_code) in enumerate(boundaries):
        end_pos = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(text)
        chunk_text = text[start_pos:end_pos].strip()

        is_code = normalise_is_code(raw_code)
        title   = _extract_title(chunk_text, raw_code)

        chunks.append(
            {
                "is_code":    is_code,
                "title":      title,
                "content":    chunk_text,
                "char_count": len(chunk_text),
            }
        )

    # Sanity check
    print(
        f"[chunker] Created {len(chunks)} chunks. "
        f"Avg size: {sum(c['char_count'] for c in chunks) // len(chunks):,} chars."
    )
    _quality_check(chunks)

    return chunks


# ── Quality checks ─────────────────────────────────────────────────────────────

def _quality_check(chunks: list[dict]) -> None:
    """Print warnings for unusual chunk distributions."""
    if len(chunks) < 50:
        print(
            f"[chunker] WARNING: Only {len(chunks)} chunks found. "
            "Expected hundreds for a full BIS SP 21 document. "
            "Check that the regex matches your PDF's IS code format."
        )
    if len(chunks) > 2000:
        print(
            f"[chunker] WARNING: {len(chunks)} chunks found. "
            "This is unexpectedly high. Check for false-positive IS matches."
        )

    tiny = [c for c in chunks if c["char_count"] < 50]
    if tiny:
        print(f"[chunker] WARNING: {len(tiny)} chunks have < 50 chars. Inspect them.")


# ── Persistence helpers ────────────────────────────────────────────────────────

def save_chunks(chunks: list[dict], output_path: str) -> None:
    """Serialise chunks to JSON."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(chunks, fh, indent=2, ensure_ascii=False)
    print(f"[chunker] Chunks saved to {output_path}")


def load_chunks(path: str) -> list[dict]:
    """Load chunks from a JSON file."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ── CLI helper ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Chunk cleaned BIS SP 21 text by IS code")
    parser.add_argument("--in",  dest="input",  required=True, help="Cleaned text file")
    parser.add_argument("--out", dest="output", default="data/chunks.json")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as fh:
        cleaned = fh.read()

    chunks = chunk_by_standard(cleaned)
    save_chunks(chunks, args.output)

    # Preview first 3 chunks
    print("\n── First 3 chunks ──────────────────────────────")
    for c in chunks[:3]:
        print(f"  IS Code : {c['is_code']}")
        print(f"  Title   : {c['title'] or '(none)'}")
        print(f"  Chars   : {c['char_count']}")
        print()
