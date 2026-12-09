
"""
retrieval_service.py

Builds a FAISS index from document chunks and retrieves the most
relevant chunk(s) for a given user question.
"""

import faiss
import numpy as np

from .chunker import load_and_chunk_documents
from .embedding_service import get_embeddings, get_embedding

class RAGRetriever:
    def __init__(self):
        # 1. Load and chunk all documents
        self.chunks = load_and_chunk_documents()
        print(f"Loaded {len(self.chunks)} chunks for indexing.")

        # 2. Convert all chunk texts into embeddings
        texts = [chunk["text"] for chunk in self.chunks]
        embeddings = get_embeddings(texts)
        embeddings = np.array(embeddings).astype("float32")

        # 3. Build a FAISS index (flat = simple exact nearest-neighbor search,
        #    perfectly fine for a small dataset like ours)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

        print(f"FAISS index built with {self.index.ntotal} vectors "
              f"of dimension {dimension}.")

    def retrieve(self, question: str, top_k: int = 1):
        """
        Given a question, returns the top_k most relevant chunks.
        """
        query_vector = get_embedding(question)
        query_vector = np.array([query_vector]).astype("float32")

        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                "text": self.chunks[idx]["text"],
                "source": self.chunks[idx]["source"],
                "distance": float(dist)
            })
        return results


# Quick test when running this file directly
if __name__ == "__main__":
    retriever = RAGRetriever()

    test_question = "What is the purpose of a firewall?"
    print(f"\nQuestion: {test_question}")
    results = retriever.retrieve(test_question, top_k=2)

    for i, r in enumerate(results):
        print(f"\n--- Result {i+1} (source: {r['source']}, distance: {r['distance']:.4f}) ---")
        print(r["text"][:150] + "...")