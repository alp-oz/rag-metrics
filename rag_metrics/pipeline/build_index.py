# pipeline/build_index.py

import argparse
from pathlib import Path

from .ingestion import load_pdf
from .chunking import chunk_documents
from .embeddings import embed_documents
from .index import build_faiss_index, save_index


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index from PDF")
    parser.add_argument("--pdf", type=str, required=True,
                        help="Path relative to project root (e.g. data/raw/sample.pdf)")
    parser.add_argument("--output", type=str, default="data/processed",
                        help="Output folder for index and metadata")

    args = parser.parse_args()

    # Project root
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    pdf_path = PROJECT_ROOT / args.pdf
    output_dir = PROJECT_ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading PDF...")
    docs = load_pdf(str(pdf_path))
    print(f"Loaded {len(docs)} pages.")

    print("Chunking documents...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings...")
    embedded_chunks = embed_documents(chunks)

    print("Building FAISS index...")
    index, metadata = build_faiss_index(embedded_chunks)

    print("Saving index...")
    save_index(
        index=index,
        metadata=metadata,
        output_dir=str(output_dir)
    )

    print("\nIndex successfully built and saved.")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
