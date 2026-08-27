"""Embeddings generation using HuggingFace sentence-transformers."""

from functools import lru_cache
import os

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_embeddings_model(model_name: str | None = None, device: str | None = None) -> "SentenceTransformer":
    """Load the embeddings model with caching.
    
    Args:
        model_name: Model identifier from HuggingFace. Defaults to env var EMBEDDINGS_MODEL.
        device: Device to run the model on ('cpu', 'cuda', 'mps'). Defaults to env var EMBEDDINGS_DEVICE.
    
    Returns:
        Loaded SentenceTransformer model.
    """
    from sentence_transformers import SentenceTransformer

    if model_name is None:
        model_name = os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if device is None:
        device = os.getenv("EMBEDDINGS_DEVICE", "cpu")
    
    return SentenceTransformer(model_name, device=device)


def embed_text(text: str, model_name: str | None = None) -> list[float]:
    """Generate embeddings for a single text string.
    
    Args:
        text: Text to embed.
        model_name: Model identifier. Uses cached model if not specified.
    
    Returns:
        Embedding as a list of floats.
    """
    model = get_embeddings_model(model_name)
    embedding = model.encode(text, convert_to_numpy=True)
    return np.asarray(embedding).tolist()


def embed_batch(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    """Generate embeddings for multiple texts efficiently.
    
    Args:
        texts: List of texts to embed.
        model_name: Model identifier. Uses cached model if not specified.
    
    Returns:
        List of embeddings (each as a list of floats).
    """
    if not texts:
        return []
    
    model = get_embeddings_model(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True)
    return np.asarray(embeddings).tolist()
