
"""
embedding_service.py

Converts text chunks into embeddings (numeric vectors representing meaning)
using a small, local sentence-transformer model.
"""

from sentence_transformers import SentenceTransformer

# Loaded once when this module is imported - reused for all embedding calls.
# 'all-MiniLM-L6-v2' is small, fast, and runs fully offline after first download.
_model = SentenceTransformer("all-MiniLM-L6-v2")


def get_embedding(text: str):
    """
    Converts a single piece of text into an embedding vector.
    """
    return _model.encode(text)


def get_embeddings(texts: list[str]):
    """
    Converts a list of texts into a list of embedding vectors (more efficient
    than calling get_embedding() one at a time for many chunks).
    """
    return _model.encode(texts)


# Quick test when running this file directly
if __name__ == "__main__":
    sample = "Firewalls monitor network traffic."
    vector = get_embedding(sample)
    print(f"Text: {sample}")
    print(f"Embedding length: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")