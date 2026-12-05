"""Local keyword, embedding, and rank-fusion retrieval of troubleshooting cases."""

import re
import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi


class EmbeddingError(RuntimeError):
    """The embedding model or its output is unavailable/invalid."""


_MODEL_LOCK = threading.RLock()
_MODEL = None


def load_encoder():
    """Load one pinned CPU model per process; failed loads may be retried."""
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            try:
                from sentence_transformers import SentenceTransformer

                _MODEL = SentenceTransformer(
                    "sentence-transformers/all-MiniLM-L6-v2",
                    revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
                    device="cpu",
                    trust_remote_code=False,
                    model_kwargs={"use_safetensors": True},
                )
            except Exception as exc:
                raise EmbeddingError("Could not load CPU embedding model; check network and model cache") from exc
        return _MODEL


@dataclass(frozen=True)
class SearchResult:
    case: Any
    score: float


_TOKEN = re.compile(r"[\w]+(?:\.[\w]+)*", re.UNICODE)
_FIELDS = ("title", "error_message", "problem_description", "solution", "language", "framework", "error_type", "version")


def _text(case: Any) -> str:
    return " ".join(str(getattr(case, field, "") or "") for field in _FIELDS)


def _tokens(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN.finditer(text):
        identifier = match.group().casefold()
        tokens.append(identifier)
        if "." in identifier or "_" in identifier:
            tokens.extend(part for part in re.split(r"[._]", identifier) if part)
            tokens.extend(part for part in identifier.split(".") if part != identifier)
    return tokens


class RetrievalEngine:
    def __init__(self, cases, encoder=None):
        self.cases = tuple(cases)
        self.encoder = encoder
        self.texts = [_text(case) for case in self.cases]
        self.tokens = [_tokens(text) for text in self.texts]
        self.bm25 = BM25Okapi(self.tokens) if self.cases else None
        self._lock = threading.RLock()
        self._document_vectors = None

    def _encode(self, texts, rows, dimension=None):
        try:
            encoder = self.encoder if self.encoder is not None else load_encoder()
            vectors = np.asarray(encoder.encode(texts), dtype=np.float64)
            if (vectors.ndim != 2 or vectors.shape[0] != rows or
                    vectors.shape[1] == 0 or
                    (dimension is not None and vectors.shape[1] != dimension) or
                    not np.isfinite(vectors).all()):
                raise ValueError("invalid embedding shape or non-finite values")
            lengths = np.linalg.norm(vectors, axis=1)
            if not np.isfinite(lengths).all() or (lengths == 0).any():
                raise ValueError("zero-length or non-finite embeddings")
            return vectors / lengths[:, None]
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Could not encode text with the embedding model") from exc

    def _dense(self, query):
        with self._lock:
            if self._document_vectors is None:
                self._document_vectors = self._encode(self.texts, len(self.cases))
            query_vector = self._encode([query], 1, self._document_vectors.shape[1])[0]
            scores = self._document_vectors @ query_vector
        return sorted(range(len(self.cases)), key=lambda i: (-scores[i], self.cases[i].id)), scores

    def search(self, query, method, k=5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonblank text")
        if method not in ("bm25", "dense", "hybrid"):
            raise ValueError("method must be bm25, dense, or hybrid")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if not self.cases:
            return []
        if method == "dense":
            indices, scores = self._dense(query)
            return [SearchResult(self.cases[i], float(scores[i])) for i in indices[:k]]
        tokens = _tokens(query)
        assert self.bm25 is not None
        scores = self.bm25.get_scores(tokens)
        query_terms = set(tokens)
        indices = [i for i, words in enumerate(self.tokens) if query_terms.intersection(words)]
        indices.sort(key=lambda i: (-scores[i], self.cases[i].id))
        if method == "hybrid":
            dense_indices, _ = self._dense(query)
            fused = {}
            for ranked in (indices[:20], dense_indices[:20]):
                for rank, i in enumerate(ranked, 1):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
            ordered = sorted(fused, key=lambda i: (-fused[i], self.cases[i].id))
            return [SearchResult(self.cases[i], fused[i]) for i in ordered[:k]]
        return [SearchResult(self.cases[i], float(scores[i])) for i in indices[:k]]
