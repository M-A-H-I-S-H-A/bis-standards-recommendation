"""
scripts/build_index.py
----------------------
Offline indexing pipeline for BIS SP 21.

Steps:
  1. Extract text from BIS SP 21 PDF
  2. Clean the raw text
  3. Chunk by IS code boundaries
  4. Generate embeddings (sentence-transformers)
  5. Build and persist FAISS index

Usage:
    python scripts/build_index.py --pdf data/bis_sp21.pdf

Optional flags:
    --backend   pdfplumber | pymupdf          (default: pdfplumber)
    --model     SentenceTransformer model     (default: BAAI/bge-small-en-v1.5)
    --index-dir Output directory for index    (default: data/index)
    --skip-extract  Re-use cached raw_text.txt if it exists
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Allow running from repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.extract       import extract_text
from src.preprocess    import clean_text
from src.chunker       import chunk_by_standard, save_chunks
from src.embedder      import Embedder
from src.index_builder import build_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build BIS SP 21 FAISS retrieval index",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--pdf",
        default="data/bis_sp21.pdf",
        help="Path to BIS SP 21 PDF",
    )
    parser.add_argument(
        "--backend",
        default="pdfplumber",
        choices=["pdfplumber", "pymupdf"],
        help="PDF extraction backend",
    )
    parser.add_argument(
        "--model",
        default="BAAI/bge-small-en-v1.5",
        help="SentenceTransformer model name",
    )
    parser.add_argument(
        "--index-dir",
        default="data/index",
        help="Directory to write FAISS index artefacts",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip PDF extraction if data/raw_text.txt already exists",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0   = time.time()

    print("=" * 60)
    print("  BIS SP 21 – Indexing Pipeline")
    print("=" * 60)

    # ── Step 1: Extract ────────────────────────────────────────────────────────
    raw_text_path     = "data/raw_text.txt"
    cleaned_text_path = "data/cleaned_text.txt"
    chunks_path       = "data/chunks.json"

    os.makedirs("data", exist_ok=True)

    if args.skip_extract and os.path.exists(raw_text_path):
        print(f"\n[1/5] Skipping extraction – using cached {raw_text_path}")
        with open(raw_text_path, encoding="utf-8") as fh:
            raw_text = fh.read()
    else:
        print(f"\n[1/5] Extracting text from PDF: {args.pdf}")
        if not os.path.exists(args.pdf):
            print(
                f"\nERROR: PDF not found at '{args.pdf}'.\n"
                "Please place your BIS SP 21 PDF at data/bis_sp21.pdf\n"
                "or pass --pdf <path> to specify a different location."
            )
            sys.exit(1)
        raw_text = extract_text(args.pdf, backend=args.backend, cache_path=raw_text_path)

    # ── Step 2: Clean ──────────────────────────────────────────────────────────
    print(f"\n[2/5] Cleaning text…")
    cleaned = clean_text(raw_text)
    with open(cleaned_text_path, "w", encoding="utf-8") as fh:
        fh.write(cleaned)
    print(f"       Cleaned text written to {cleaned_text_path}  ({len(cleaned):,} chars)")

    # ── Step 3: Chunk ──────────────────────────────────────────────────────────
    print(f"\n[3/5] Chunking by IS code boundaries…")
    chunks = chunk_by_standard(cleaned)
    save_chunks(chunks, chunks_path)

    if len(chunks) == 0:
        print("ERROR: No chunks produced. Cannot continue.")
        sys.exit(1)

    # ── Step 4: Embed ──────────────────────────────────────────────────────────
    print(f"\n[4/5] Generating embeddings with '{args.model}'…")
    embedder = Embedder(model_name=args.model)
    embeddings, metadata = embedder.embed_chunks(chunks)

    # ── Step 5: Build FAISS index ──────────────────────────────────────────────
    print(f"\n[5/5] Building FAISS index in '{args.index_dir}'…")
    build_index(embeddings, metadata, chunks, index_dir=args.index_dir)

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"  Indexing complete in {elapsed:.1f}s")
    print(f"  Standards indexed : {len(chunks)}")
    print(f"  Index directory   : {args.index_dir}")
    print("=" * 60)
    print("\nNext step:")
    print("  python inference.py --input data/sample_input.json --output data/output.json\n")


if __name__ == "__main__":
    main()
