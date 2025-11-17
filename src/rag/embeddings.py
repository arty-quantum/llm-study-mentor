from __future__ import annotations

from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str) -> SentenceTransformer:
    """
    Load and cache the sentence-transformers embedding model.
    """
    return SentenceTransformer(model_name)


def embed_texts(texts: List[str], model_name: str, batch_size: int = 32) -> List[list]:
    """
    Embed a list of texts into dense vectors (plain Python lists).
    """
    if not texts:
        return []

    model = get_embedding_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings.tolist()
