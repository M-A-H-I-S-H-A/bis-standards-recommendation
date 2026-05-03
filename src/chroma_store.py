"""
src/chroma_store.py
-------------------
ChromaDB alternative vector backend for BIS SP 21 standards.

ChromaDB advantages over FAISS for this project:
  - Persistent storage with automatic reload (no pickle/index files)
  - Built-in metadata filtering (filter by category, year range)
  - Human-readable collection inspection
  - Easier to update/delete individual entries

Usage:
    from src.chroma_store import ChromaStore

    # Build (offline, once)
    store = ChromaStore()
    store.build(chunks, embeddings)

    # Query (online)
    store = ChromaStore()
    results = store.query("33 grade ordinary portland cement", top_k=5)
    # [{"is_code": "IS 269: 1989", "title": "...", "content": "...", "score": 0.95}, ...]
"""

from __future__ import annotations

import os
import re

import numpy as np

DEFAULT_CHROMA_DIR  = "data/chroma"
COLLECTION_NAME     = "bis_standards"


class ChromaStore:
    """
    Wraps a ChromaDB persistent collection for BIS standards retrieval.

    The collection is created on first use and reloaded automatically on
    subsequent calls — no manual index serialisation needed.
    """

    def __init__(self, persist_dir: str = DEFAULT_CHROMA_DIR) -> None:
        self.persist_dir = persist_dir
        self._client     = None
        self._collection = None

    # ── Internal helpers ───────────────────────────────────────────────────────

    @property
    def client(self):
        if self._client is None:
            try:
                import chromadb
            except ImportError as exc:
                raise ImportError(
                    "chromadb not installed. Run: pip install chromadb"
                ) from exc
            self._client = chromadb.PersistentClient(path=self.persist_dir)
        return self._client

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    @staticmethod
    def _safe_id(is_code: str) -> str:
        """Convert an IS code to a safe ChromaDB document ID."""
        return re.sub(r"[^a-zA-Z0-9_-]", "_", is_code)

    # ── Build ──────────────────────────────────────────────────────────────────

    def build(
        self,
        chunks:     list[dict],
        embeddings: np.ndarray,
        batch_size: int = 100,
    ) -> None:
        """
        Populate the ChromaDB collection from chunks + pre-computed embeddings.

        Args:
            chunks:     List of chunk dicts (is_code, title, content, char_count).
            embeddings: float32 array of shape (N, D), L2-normalised.
            batch_size: Number of documents to upsert per batch.
        """
        os.makedirs(self.persist_dir, exist_ok=True)
        total = len(chunks)
        print(f"[chroma] Building collection '{COLLECTION_NAME}' with {total} documents…")

        for start in range(0, total, batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embs   = embeddings[start : start + batch_size]

            ids       = [self._safe_id(c["is_code"]) for c in batch_chunks]
            documents = [c["content"]                 for c in batch_chunks]
            metadatas = [
                {"is_code": c["is_code"], "title": c.get("title", "")}
                for c in batch_chunks
            ]
            emb_list  = batch_embs.tolist()

            self.collection.upsert(
                ids=ids,
                embeddings=emb_list,
                documents=documents,
                metadatas=metadatas,
            )
            print(f"[chroma]   Upserted {min(start + batch_size, total)}/{total}")

        print(
            f"[chroma] Collection built. "
            f"Total documents: {self.collection.count()}"
        )

    # ── Query ──────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Retrieve the top-K most similar standards for a query embedding.

        Args:
            query_embedding: float32 array of shape (1, D) or (D,).
            top_k:           Number of results to return.

        Returns:
            List of dicts with keys: is_code, title, content, score.
            Ordered most-similar first.
        """
        if query_embedding.ndim == 2:
            emb_list = query_embedding[0].tolist()
        else:
            emb_list = query_embedding.tolist()

        results = self.collection.query(
            query_embeddings=[emb_list],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        output: list[dict] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance: score = 1 - distance
            score = 1.0 - dist
            output.append(
                {
                    "is_code": meta.get("is_code", ""),
                    "title":   meta.get("title",   ""),
                    "content": doc,
                    "score":   round(score, 6),
                }
            )
        return output

    # ── Inspection helpers ─────────────────────────────────────────────────────

    def count(self) -> int:
        """Return the number of documents in the collection."""
        return self.collection.count()

    def list_codes(self) -> list[str]:
        """Return all IS codes stored in the collection."""
        results = self.collection.get(include=["metadatas"])
        return [m["is_code"] for m in results["metadatas"]]

    def exists(self) -> bool:
        """Return True if the collection already contains documents."""
        try:
            return self.count() > 0
        except Exception:
            return False

    def reset(self) -> None:
        """Delete and recreate the collection (useful for re-indexing)."""
        self.client.delete_collection(COLLECTION_NAME)
        self._collection = None
        print(f"[chroma] Collection '{COLLECTION_NAME}' reset.")
