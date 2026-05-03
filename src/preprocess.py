"""
src/preprocess.py
-----------------
Text cleaning for raw BIS SP 21 PDF output.

Operations performed (in order):
  1. Remove page-marker lines (--- PAGE N ---)
  2. Strip common BIS document headers / footers
  3. Fix cross-line hyphenation (word-\nword → wordword)
  4. Normalise unicode to ASCII
  5. Collapse excessive whitespace
  6. Strip leading/trailing whitespace

Usage:
    from src.preprocess import clean_text
    cleaned = clean_text(raw_text)
"""

from __future__ import annotations

import re
import unicodedata


# ── Individual cleaning steps ──────────────────────────────────────────────────

def _remove_page_markers(text: str) -> str:
    """Remove '--- PAGE N ---' markers injected during extraction."""
    return re.sub(r"---\s*PAGE\s*\d+\s*---", "", text)


def _remove_bis_headers_footers(text: str) -> str:
    """
    Remove repeated BIS document headers and footer patterns.

    Common patterns in SP 21:
      - "Bureau of Indian Standards"
      - "SP : 21 (S & T) : …"
      - Standalone page numbers (a lone integer on its own line)
    """
    # BIS boilerplate lines
    text = re.sub(r"(?mi)^.*bureau\s+of\s+indian\s+standards.*$", "", text)
    text = re.sub(r"(?mi)^.*SP\s*[:\.]?\s*21.*$", "", text)
    text = re.sub(r"(?mi)^.*summaries\s+of\s+indian\s+standards.*$", "", text)

    # Lone page numbers on their own line (1–4 digits, optional surrounding space)
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)

    return text


def _fix_hyphenation(text: str) -> str:
    """
    Rejoin words hyphenated across line breaks.

    e.g. "speci-\nfication" → "specification"
    """
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def _normalise_unicode(text: str) -> str:
    """
    Normalise unicode to NFKD then drop non-ASCII bytes.

    Handles curly quotes, em-dashes, non-breaking spaces, etc.
    """
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return text


def _collapse_whitespace(text: str) -> str:
    """
    Collapse:
      - runs of spaces/tabs → single space
      - 3+ consecutive newlines → two newlines (blank paragraph separator)
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


# ── Public API ─────────────────────────────────────────────────────────────────

def clean_text(raw_text: str) -> str:
    """
    Full cleaning pipeline for BIS SP 21 extracted text.

    Args:
        raw_text: String returned by src.extract.extract_text().

    Returns:
        Cleaned text ready for chunking.
    """
    text = raw_text

    text = _remove_page_markers(text)
    text = _remove_bis_headers_footers(text)
    text = _fix_hyphenation(text)
    text = _normalise_unicode(text)
    text = _collapse_whitespace(text)

    return text.strip()


def clean_and_save(raw_text: str, output_path: str) -> str:
    """
    Clean text and write to disk.

    Returns:
        The cleaned text string.
    """
    import os

    cleaned = clean_text(raw_text)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(cleaned)
    print(f"[preprocess] Cleaned text written to {output_path}  ({len(cleaned):,} chars)")
    return cleaned


# ── CLI helper ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean extracted BIS SP 21 text")
    parser.add_argument("--in",  dest="input",  required=True, help="Raw text file (output of extract.py)")
    parser.add_argument("--out", dest="output", default="data/cleaned_text.txt")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as fh:
        raw = fh.read()

    clean_and_save(raw, args.output)
    print("Done.")
