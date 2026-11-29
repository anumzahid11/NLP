"""Semantic search with our own Word2Vec embeddings (manual cosine + Top2Vec)."""
import numpy as np
import pandas as pd

from src.text_utils import preprocess


def embed_tokens(wv, tokens: list[str]) -> np.ndarray:
    """Average the Word2Vec vectors of the tokens we know. Unknown words are skipped."""
    vectors = [wv[t] for t in tokens if t in wv.key_to_index]
    if not vectors:
        return np.zeros(wv.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """cos(q, d) = q.d / (|q| |d|), computed for every row d of the matrix."""
    q_norm = np.linalg.norm(query_vec)
    d_norms = np.linalg.norm(matrix, axis=1)
    return (matrix @ query_vec) / (d_norms * q_norm + 1e-10)


class Word2VecSearch:
    """Document vector = mean of word vectors; ranking = cosine similarity."""

    def __init__(self, wv, docs: pd.DataFrame, text_col: str = "text"):
        self.wv = wv
        self.docs = docs.reset_index(drop=True)
        self.doc_vectors = np.vstack(
            [embed_tokens(wv, preprocess(t)) for t in self.docs[text_col]]
        )

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        query_vec = embed_tokens(self.wv, preprocess(query))
        scores = cosine_similarity(query_vec, self.doc_vectors)
        top = np.argsort(-scores)[:k]
        results = self.docs.iloc[top].copy()
        results.insert(0, "score", scores[top].round(4))
        results.insert(0, "rank", range(1, len(top) + 1))
        return results


class Word2VecEmbedder:
    """Callable that turns a list of texts into L2-normalised Word2Vec vectors.

    Top2Vec accepts any callable as `embedding_model`, so passing this makes
    Top2Vec use OUR trained Word2Vec embeddings instead of a pretrained model.
    """

    def __init__(self, wv):
        self.wv = wv

    def __call__(self, texts: list[str]) -> np.ndarray:
        vecs = np.vstack([embed_tokens(self.wv, preprocess(t)) for t in texts])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-10, None)
