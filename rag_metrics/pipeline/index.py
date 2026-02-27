# pipeline/index.py

import faiss
import numpy as np
import json
from pathlib import Path


def build_faiss_index(embedded_chunks):
    embeddings = np.array([c["embedding"] for c in embedded_chunks]).astype("float32")
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    metadata = [c["text"] for c in embedded_chunks]

    return index, metadata


def save_index(index, metadata, output_dir):
    output_dir = Path(output_dir)

    faiss.write_index(index, str(output_dir / "faiss_index.idx"))

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f)


def load_index(input_dir):
    input_dir = Path(input_dir)

    index = faiss.read_index(str(input_dir / "faiss_index.idx"))

    with open(input_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return index, metadata
