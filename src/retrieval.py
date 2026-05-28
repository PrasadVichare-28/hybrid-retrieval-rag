"""
Hybrid Retrieval System — Production Version
=============================================
Architecture changes from the base project:
  1. FAISS (in-memory, recomputed on every start) → Qdrant (persistent vector store)
     - Vectors are embedded ONCE via ingest.py and stored on disk inside the
       Qdrant Docker volume. The app never re-embeds the knowledge base.
     - Cold start goes from ~5s (embedding 500 rows) to ~0.2s (just open a socket).

  2. Embedding cache added to _semantic_scores()
     - The only OpenAI API call at query time is embedding the complaint text.
     - If the same query string is seen again (same session), the cached vector
       is returned immediately — no API call, no latency.
     - Cache is in-process (Python dict) keyed on MD5(query). Survives for the
       lifetime of the HybridRetriever instance (app session).

  3. TF-IDF index is unchanged — it still rebuilds from the CSV at startup.
     - At 500-1000 rows this takes < 0.5s and uses no external dependencies.
     - TF-IDF doesn't need persistence because it's deterministic and fast.

Hybrid scoring formula (unchanged):
    hybrid_score = alpha * minmax(semantic) + (1 - alpha) * minmax(keyword)
"""

import hashlib
import os
from typing import Optional

import numpy as np
import pandas as pd
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import ScoredPoint
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import settings


class HybridRetriever:
    """
    Retrieves support KB entries using a hybrid of:
      - Semantic search via OpenAI embeddings stored in Qdrant
      - Keyword search via TF-IDF cosine similarity (in-process)

    Designed for separation of concerns:
      - Ingestion (embedding the KB) is done once offline via ingest.py
      - This class handles query-time retrieval only
    """

    def __init__(
        self,
        kb_path: Optional[str] = None,
        alpha: Optional[float] = None,
        qdrant_host: Optional[str] = None,
        qdrant_port: Optional[int] = None,
        collection_name: Optional[str] = None,
    ):
        """
        Connect to Qdrant and build the TF-IDF index from the KB CSV.

        Args:
            kb_path: Path to knowledge_base.csv. Defaults to settings.KB_PATH.
            alpha: Semantic weight (0.0–1.0). Defaults to settings.ALPHA.
            qdrant_host: Qdrant host. Defaults to settings.QDRANT_HOST.
            qdrant_port: Qdrant port. Defaults to settings.QDRANT_PORT.
            collection_name: Qdrant collection name. Defaults to settings.QDRANT_COLLECTION.
        """
        settings.validate()

        self.alpha = alpha if alpha is not None else settings.ALPHA
        self.collection = collection_name or settings.QDRANT_COLLECTION

        # OpenAI client — used only for embedding the query, not the KB
        self.openai = OpenAI(api_key=settings.OPENAI_API_KEY)

        # Qdrant client — connects to the running Docker container
        self.qdrant = QdrantClient(
            host=qdrant_host or settings.QDRANT_HOST,
            port=qdrant_port or settings.QDRANT_PORT,
        )

        # Embedding cache: MD5(query) → np.ndarray of shape (1, EMBEDDING_DIM)
        # Avoids redundant OpenAI API calls for repeated queries in the same session
        self._embed_cache: dict[str, np.ndarray] = {}

        # Load KB into DataFrame — used by TF-IDF and to hydrate results
        kb_path = kb_path or settings.KB_PATH
        self.df = pd.read_csv(kb_path)

        # Build search_text and TF-IDF index from the CSV
        self._build_search_text()
        self._build_tfidf_index()

    # ------------------------------------------------------------------
    # Index construction (TF-IDF only — Qdrant index built by ingest.py)
    # ------------------------------------------------------------------

    def _build_search_text(self) -> None:
        """
        Concatenate category + subcategory + issue_description into a single
        search_text column used by the TF-IDF vectorizer.
        """
        self.df["search_text"] = (
            self.df["category"].fillna("")
            + " "
            + self.df["subcategory"].fillna("")
            + " "
            + self.df["issue_description"].fillna("")
        )

    def _build_tfidf_index(self) -> None:
        """
        Fit TF-IDF vectorizer on all KB rows and pre-normalise the matrix.
        Runs in < 0.5s even at 1000 rows — no need to persist.

        ngram_range=(1,2): captures "UPI" and "UPI failure" as separate features
        max_features=10_000: vocabulary cap for efficiency
        stop_words="english": removes filler words that dilute similarity
        """
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=10_000,
        )
        self.tfidf_matrix = self.tfidf.fit_transform(self.df["search_text"])
        # Pre-normalise once so query-time dot product == cosine similarity
        self.tfidf_matrix_norm = normalize(self.tfidf_matrix, norm="l2")

    # ------------------------------------------------------------------
    # Embedding (with cache)
    # ------------------------------------------------------------------

    def _embed(self, texts: list[str]) -> np.ndarray:
        """
        Call OpenAI Embeddings API and return a float32 numpy array.

        Args:
            texts: List of strings to embed.

        Returns:
            Array of shape (len(texts), EMBEDDING_DIM).
        """
        response = self.openai.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=texts,
        )
        return np.array(
            [item.embedding for item in response.data], dtype=np.float32
        )

    def _embed_with_cache(self, query: str) -> np.ndarray:
        """
        Return the embedding for a query string, using the in-process cache
        to avoid redundant OpenAI API calls.

        Cache key: MD5 of the lowercased, stripped query string.
        This means "UPI failed" and "  UPI failed  " share the same cache entry.

        Returns:
            Array of shape (1, EMBEDDING_DIM).
        """
        key = hashlib.md5(query.strip().lower().encode()).hexdigest()
        if key not in self._embed_cache:
            self._embed_cache[key] = self._embed([query])
        return self._embed_cache[key]

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _semantic_scores(self, query: str) -> np.ndarray:
        """
        Query Qdrant for cosine similarity scores against all KB vectors.

        Why search with limit=len(df)?
        We need a score for EVERY row so we can blend with TF-IDF scores by
        position. Qdrant returns only the top-k by default; we ask for all rows
        then reorder by the original DataFrame index.

        Score shifting: Qdrant cosine scores are in [-1, 1]. We shift to [0, 1]
        so the semantic signal is compatible with TF-IDF scores (always >= 0)
        before the hybrid blend.

        Returns:
            1-D float32 array of length len(df), aligned to DataFrame row order.
        """
        query_vec = self._embed_with_cache(query)
        query_vec_norm = normalize(query_vec, norm="l2")[0].tolist()

        # Search all rows — we need scores for every KB entry to blend correctly
        results: list[ScoredPoint] = self.qdrant.search(
            collection_name=self.collection,
            query_vector=query_vec_norm,
            limit=len(self.df),
            with_payload=True,
        )

        # Map Qdrant results (scored by similarity, unordered by KB row) back
        # to DataFrame row positions using the row_index stored in the payload
        n = len(self.df)
        scores = np.zeros(n, dtype=np.float32)
        for point in results:
            row_idx = point.payload.get("row_index")
            if row_idx is not None and 0 <= row_idx < n:
                scores[row_idx] = point.score

        # Shift cosine similarity from [-1, 1] → [0, 1]
        scores = (scores + 1) / 2
        return scores

    def _keyword_scores(self, query: str) -> np.ndarray:
        """
        Compute TF-IDF cosine similarity between the query and every KB row.

        Returns:
            1-D float32 array of length len(df), values in [0, 1].
        """
        query_vec = self.tfidf.transform([query])
        query_norm = normalize(query_vec, norm="l2")
        scores = (self.tfidf_matrix_norm @ query_norm.T).toarray().flatten()
        return scores.astype(np.float32)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: Optional[int] = None) -> pd.DataFrame:
        """
        Retrieve the top-k most relevant KB entries using the hybrid score.

        Algorithm:
          1. Compute semantic scores from Qdrant (cosine sim, shifted to [0,1])
          2. Compute keyword scores from TF-IDF (cosine sim, already in [0,1])
          3. Min-max normalise both score vectors independently
             — critical: without this, semantic scores dominate purely because
               their absolute range is larger than keyword scores
          4. Blend: hybrid = alpha * semantic_norm + (1 - alpha) * keyword_norm
          5. Return top-k rows sorted by hybrid score descending, with three
             score columns attached for transparency

        Args:
            query: Customer complaint text.
            top_k: Number of results. Defaults to settings.TOP_K.

        Returns:
            DataFrame with top-k KB rows plus hybrid_score, semantic_score,
            keyword_score columns.
        """
        top_k = top_k or settings.TOP_K

        semantic = self._semantic_scores(query)
        keyword = self._keyword_scores(query)

        def _minmax(arr: np.ndarray) -> np.ndarray:
            rng = arr.max() - arr.min()
            return (arr - arr.min()) / rng if rng > 0 else np.zeros_like(arr)

        hybrid = self.alpha * _minmax(semantic) + (1 - self.alpha) * _minmax(keyword)

        top_indices = np.argsort(hybrid)[::-1][:top_k]
        result = self.df.iloc[top_indices].copy()
        result["hybrid_score"] = hybrid[top_indices]
        result["semantic_score"] = semantic[top_indices]
        result["keyword_score"] = keyword[top_indices]

        return result.reset_index(drop=True)

    @property
    def cache_stats(self) -> dict:
        """Return embedding cache stats — useful for debugging and logging."""
        return {
            "cached_queries": len(self._embed_cache),
            "cache_keys": list(self._embed_cache.keys()),
        }
