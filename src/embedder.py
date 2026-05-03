"""
src/embedder.py
---------------
Embedding generation using sentence-transformers.

Default model: BAAI/bge-small-en-v1.5
  - 384-dimensional vectors
  - Excellent retrieval performance on technical text
  - ~130 MB download on first use

All embeddings are L2-normalised so cosine similarity equals dot product,
which lets us use FAISS IndexFlatIP directly.

Usage:
    from src.embedder import Embedder
    embedder = Embedder()
    embeddings, metadata = embedder.embed_chunks(chunks)
"""

from __future__ import annotations

import numpy as np


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE    = 32


class Embedder:
    """
    Wraps a SentenceTransformer model for chunk and query embedding.

    The model is loaded lazily on the first call to embed_chunks()
    or embed_query() so that importing this module is cheap.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    # ── Lazy model loading ─────────────────────────────────────────────────────

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            print(f"[embedder] Loading model '{self.model_name}'…")
            self._model = SentenceTransformer(self.model_name)
            print(
                f"[embedder] Model loaded. "
                f"Embedding dimension: {self._model.get_sentence_embedding_dimension()}"
            )
        return self._model

    # ── Enriched text helper ───────────────────────────────────────────────────

    @staticmethod
    def _enrich(chunk: dict) -> str:
        """
        Build an enriched text string for a chunk.

        Prepending structured metadata (IS code, title, category) gives the
        embedding model a clear semantic signal and improves retrieval.
        """
        from src.chunker import enrich_chunk  # avoid circular at module level

        return enrich_chunk(chunk)

    # ── Chunk embedding ────────────────────────────────────────────────────────

    def embed_chunks(
        self,
        chunks: list[dict],
        batch_size: int = BATCH_SIZE,
    ) -> tuple[np.ndarray, list[dict]]:
        """
        Generate normalised embeddings for a list of chunk dicts.

        Args:
            chunks:     List of chunk dicts (output of chunker.chunk_by_standard).
            batch_size: Number of texts to encode per forward pass.

        Returns:
            embeddings : float32 numpy array of shape (N, D), L2-normalised.
            metadata   : list of dicts with keys 'is_code' and 'title' —
                         positionally aligned with *embeddings*.
        """
        texts    = [self._enrich(c) for c in chunks]
        metadata = [{"is_code": c["is_code"], "title": c["title"]} for c in chunks]

        print(f"[embedder] Embedding {len(texts)} chunks (batch_size={batch_size})…")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # L2 normalise → cosine = dot product
            convert_to_numpy=True,
        ).astype(np.float32)

        print(f"[embedder] Done. Shape: {embeddings.shape}")
        return embeddings, metadata

    # ── Query embedding ────────────────────────────────────────────────────────

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.

        For BGE models the recommended practice is to prepend
        "Represent this sentence: " to queries (but NOT to documents).

        Returns:
            float32 array of shape (1, D), L2-normalised.
        """
        # BGE query prefix improves retrieval for this model family
        if "bge" in self.model_name.lower():
            query_text = f"Represent this sentence: {query}"
        else:
            query_text = query

        embedding = self.model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        return embedding  # shape (1, D)


# ── Module-level convenience functions ────────────────────────────────────────

def get_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Return a (potentially cached) Embedder instance."""
    return Embedder(model_name=model_name)


# ── CLI helper ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Generate embeddings for BIS chunks")
    parser.add_argument("--chunks", default="data/chunks.json", help="Chunks JSON file")
    parser.add_argument("--model",  default=DEFAULT_MODEL,      help="SentenceTransformer model name")
    args = parser.parse_args()

    with open(args.chunks, encoding="utf-8") as fh:
        chunks = json.load(fh)

    embedder   = Embedder(model_name=args.model)
    embeddings, metadata = embedder.embed_chunks(chunks)

    print(f"\nEmbeddings shape : {embeddings.shape}")
    print(f"First IS code    : {metadata[0]['is_code']}")
    print(f"Norm of first emb: {float(np.linalg.norm(embeddings[0])):.4f}  (should be ~1.0)")
