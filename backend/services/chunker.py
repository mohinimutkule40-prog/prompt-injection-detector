
"""
chunker.py

Splits documents into paragraph-based chunks for embedding and retrieval.
"""

from pathlib import Path

DOCUMENTS_DIR = Path(__file__).resolve().parent.parent.parent / "documents"


def load_and_chunk_documents():
    """
    Reads every .txt file in the documents/ folder and splits each one
    into paragraph-based chunks.

    Returns a list of dicts: [{"text": ..., "source": ...}, ...]
    """
    chunks = []

    for file_path in DOCUMENTS_DIR.glob("*.txt"):
        content = file_path.read_text(encoding="utf-8")

        # Split on blank lines (paragraph breaks), strip whitespace,
        # and skip any empty leftover pieces.
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        for paragraph in paragraphs:
            chunks.append({
                "text": paragraph,
                "source": file_path.name
            })

    return chunks


# Quick test when running this file directly
if __name__ == "__main__":
    all_chunks = load_and_chunk_documents()
    print(f"Total chunks created: {len(all_chunks)}\n")
    for i, chunk in enumerate(all_chunks):
        print(f"--- Chunk {i+1} (from {chunk['source']}) ---")
        print(chunk["text"][:100] + "...")
        print()