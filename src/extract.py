"""
src/extract.py
--------------
PDF text extraction from BIS SP 21 document.

Supports two backends:
  - pdfplumber  (default, more accurate for structured text)
  - PyMuPDF     (faster, better reading order on some layouts)

Usage:
    from src.extract import extract_text
    raw_text = extract_text("data/bis_sp21.pdf")
"""

from __future__ import annotations

import os
from pathlib import Path


# ── pdfplumber backend ─────────────────────────────────────────────────────────

def _extract_pdfplumber(pdf_path: str) -> str:
    """Extract full text from a PDF using pdfplumber."""
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError("pdfplumber not installed. Run: pip install pdfplumber") from exc

    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append(f"--- PAGE {page_num} ---\n{text}")
    return "\n".join(pages)


# ── PyMuPDF backend ────────────────────────────────────────────────────────────

def _extract_pymupdf(pdf_path: str) -> str:
    """Extract full text from a PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf") from exc

    pages: list[str] = []
    with fitz.open(pdf_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text()
            if text and text.strip():
                pages.append(f"--- PAGE {page_num} ---\n{text}")
    return "\n".join(pages)


# ── Public API ─────────────────────────────────────────────────────────────────

def extract_text(
    pdf_path: str,
    backend: str = "pdfplumber",
    cache_path: str | None = None,
) -> str:
    """
    Extract full text from a PDF file.

    Args:
        pdf_path:   Path to the BIS SP 21 PDF.
        backend:    "pdfplumber" (default) or "pymupdf".
        cache_path: If provided, write raw text to this path and read from it
                    on subsequent calls (avoids re-parsing on reruns).

    Returns:
        Raw extracted text as a single string.
    """
    pdf_path = str(Path(pdf_path).resolve())
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # --- Cache read ---------------------------------------------------------
    if cache_path and os.path.exists(cache_path):
        print(f"[extract] Loading cached text from {cache_path}")
        with open(cache_path, encoding="utf-8") as fh:
            return fh.read()

    # --- Extraction ---------------------------------------------------------
    print(f"[extract] Extracting text from {pdf_path} using {backend}…")
    if backend == "pymupdf":
        raw_text = _extract_pymupdf(pdf_path)
    else:
        raw_text = _extract_pdfplumber(pdf_path)

    print(f"[extract] Extracted {len(raw_text):,} characters.")

    # --- Cache write --------------------------------------------------------
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as fh:
            fh.write(raw_text)
        print(f"[extract] Raw text cached to {cache_path}")

    return raw_text


# ── CLI helper ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract text from BIS SP 21 PDF")
    parser.add_argument("--pdf",     required=True,            help="Path to BIS SP 21 PDF")
    parser.add_argument("--out",     default="data/raw_text.txt", help="Output text file path")
    parser.add_argument("--backend", default="pdfplumber",     choices=["pdfplumber", "pymupdf"])
    args = parser.parse_args()

    text = extract_text(args.pdf, backend=args.backend, cache_path=args.out)
    print(f"Done. Written to {args.out}")
