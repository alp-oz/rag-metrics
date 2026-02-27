# evaluation/rag_core.py

import os
import json
import numpy as np
import faiss
from pathlib import Path
from openai import OpenAI
from ..pipeline.embeddings import embed_query

# -------------------------------
# Setup OpenAI
# -------------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# -------------------------------
# Load FAISS index
from pathlib import Path

# This assumes the folder structure:
# ~/PyProjects/trust-aware-rag/
# ├─ data/
# │  └─ processed/
# ├─ rag_metrics/
# │  ├─ pipeline/
# │  └─ evaluation/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

faiss_path = DATA_DIR / "faiss_index.idx"
metadata_path = DATA_DIR / "metadata.json"

if not faiss_path.exists():
    raise FileNotFoundError(f"FAISS index not found at {faiss_path}")

if not metadata_path.exists():
    raise FileNotFoundError(f"Metadata not found at {metadata_path}")

def load_index():
    if not faiss_path.exists():
        raise FileNotFoundError(f"FAISS index not found at {faiss_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found at {metadata_path}")

    index = faiss.read_index(str(faiss_path))

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return index, metadata

index, texts = load_index()


# -------------------------------
# Retrieval
# -------------------------------
def retrieve_top_k(query_text, k=3):
    query_embedding = embed_query(query_text)
    query_vector = np.array([query_embedding], dtype="float32")

    distances, indices = index.search(query_vector, k)

    distances = distances[0].tolist()
    indices = indices[0].tolist()

    retrieved_chunks = [texts[idx] for idx in indices]

    return retrieved_chunks, distances, indices


# -------------------------------
# Generation
# -------------------------------
def generate_answer(chunks, question):

    context = "\n\n---\n\n".join(chunks)

    prompt = f"""
You are a careful research assistant.

Answer the question using ONLY the provided context.
Quote exact terms when possible.
If the answer is not present, say you do not know.

Context:
{context}

Question:
{question}

Answer:
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content.strip()


def generate_paraphrases(question, n=5):
    prompt = f"""
Generate {n} alternative ways to ask the following question,
keeping the meaning intact. List them on separate lines:

"{question}"
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )

    lines = response.choices[0].message.content.strip().split("\n")
    return [l.strip() for l in lines if l.strip()]

# What is the term Hegel uses that means to deny and to preserve?