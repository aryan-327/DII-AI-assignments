"""Vectorized cosine similarity search over random 64-dimensional embeddings."""

import numpy as np
import pandas as pd


def cosine_similarity_search(
    num_items: int = 1000,
    embedding_dim: int = 64,
    top_k: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate random embeddings and return the top-k cosine similarity matches.

    Args:
        num_items: Number of item embeddings in the corpus.
        embedding_dim: Dimensionality of each embedding vector.
        top_k: Number of highest-similarity matches to return.
        seed: Random seed for reproducible embedding generation.

    Returns:
        DataFrame with columns 'Rank', 'Item Index', and 'Similarity Score'.
    """
    rng = np.random.default_rng(seed)
    item_embeddings = rng.standard_normal((num_items, embedding_dim))
    query_embedding = rng.standard_normal(embedding_dim)

    # Single vectorized NumPy expression for cosine similarity (zero loops).
    similarities = (item_embeddings @ query_embedding) / (
        np.linalg.norm(item_embeddings, axis=1) * np.linalg.norm(query_embedding)
    )

    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = np.round(similarities[top_indices], 4)

    return pd.DataFrame(
        {
            "Rank": np.arange(1, top_k + 1),
            "Item Index": top_indices,
            "Similarity Score": top_scores,
        }
    )


if __name__ == "__main__":
    top_matches = cosine_similarity_search()
    print(top_matches.to_string(index=False))
