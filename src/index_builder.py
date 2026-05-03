"""
src/index_builder.py
--------------------
Build, save, and load the FAISS vector index for BIS SP 21 standards.

Index type: IndexFlatIP  (Inner Product over L2-normalised vectors = cosine sim)

Artefacts written to *index_dir*:
  bis_standards.index  – FAISS binary index
  metadata.pkl         – list of {is_code, title} dicts (positionally aligned)
  chunks.json          – full chunk objects (is_code, title, content, char_count)

Usage:
    from src.index_builder import build_index, load_index
    build_index(embeddings, metadata, chunks)
    index, metadata, chunks = load_index()
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np


DEFAULT_INDEX_DIR = "data/index"


# ── Build ──────────────────────────────────────────────────────────────────────

def build_index(
    embeddings: np.ndarray,
    metadata: list[dict],
    chunks: list[dict],
    index_dir: str = DEFAULT_INDEX_DIR,
) -> None:
    """
    Build a FAISS IndexFlatIP from pre-computed embeddings and persist all
    artefacts to *index_dir*.

    Args:
        embeddings: float32 array of shape (N, D), L2-normalised.
        metadata:   List of N dicts with 'is_code' and 'title'.
        chunks:     List of N chunk dicts (content included).
        index_dir:  Directory where artefacts are written.
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu") from exc

    assert len(embeddings) == len(metadata) == len(chunks), (
        f"Length mismatch: {len(embeddings)} embeddings, "
        f"{len(metadata)} metadata, {len(chunks)} chunks"
    )

    os.makedirs(index_dir, exist_ok=True)

    dimension = embeddings.shape[1]
    print(f"[index_builder] Building IndexFlatIP  dim={dimension}, n={len(embeddings)}")

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))

    # ── Save artefacts ─────────────────────────────────────────────────────────
    index_path    = os.path.join(index_dir, "bis_standards.index")
    metadata_path = os.path.join(index_dir, "metadata.pkl")
    chunks_path   = os.path.join(index_dir, "chunks.json")

    faiss.write_index(index, index_path)
    print(f"[index_builder] FAISS index saved → {index_path}")

    with open(metadata_path, "wb") as fh:
        pickle.dump(metadata, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[index_builder] Metadata saved   → {metadata_path}")

    with open(chunks_path, "w", encoding="utf-8") as fh:
        json.dump(chunks, fh, indent=2, ensure_ascii=False)
    print(f"[index_builder] Chunks saved     → {chunks_path}")

    print(
        f"[index_builder] Index ready: {index.ntotal} vectors, "
        f"{dimension}-dimensional."
    )


# ── Load ───────────────────────────────────────────────────────────────────────

def load_index(
    index_dir: str = DEFAULT_INDEX_DIR,
) -> tuple:
    """
    Load FAISS index, metadata, and chunks from disk.

    Returns:
        (faiss.Index, metadata: list[dict], chunks: list[dict])
    """
    try:
        import faiss
    except ImportError as exc:
        raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu") from exc

    index_path    = os.path.join(index_dir, "bis_standards.index")
    metadata_path = os.path.join(index_dir, "metadata.pkl")
    chunks_path   = os.path.join(index_dir, "chunks.json")

    for path in (index_path, metadata_path, chunks_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Index artefact not found: {path}\n"
                "Run  python scripts/build_index.py  first."
            )

    index = faiss.read_index(index_path)

    with open(metadata_path, "rb") as fh:
        metadata = pickle.load(fh)

    with open(chunks_path, encoding="utf-8") as fh:
        chunks = json.load(fh)

    print(
        f"[index_builder] Loaded index: {index.ntotal} vectors, "
        f"{len(metadata)} metadata entries."
    )
    return index, metadata, chunks


# ── Index statistics ───────────────────────────────────────────────────────────

def index_stats(index_dir: str = DEFAULT_INDEX_DIR) -> dict:
    """Return a summary dict of index stats (useful for diagnostics)."""
    try:
        import faiss
    except ImportError:
        return {"error": "faiss-cpu not installed"}

    index_path = os.path.join(index_dir, "bis_standards.index")
    if not os.path.exists(index_path):
        return {"error": f"Index not found at {index_path}"}

    index = faiss.read_index(index_path)
    return {
        "total_vectors": index.ntotal,
        "dimension":     index.d,
        "index_dir":     index_dir,
    }
