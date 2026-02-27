# RAG-Metrics

A modular framework for evaluating Retrieval-Augmented Generation (RAG) systems using retrieval stability, entropy, embedding robustness, and aggregated trust scoring.

This project focuses on diagnosing reliability in RAG pipelines rather than only measuring answer correctness.

---

## Overview

Retrieval-Augmented Generation combines:

1. Vector-based document retrieval
2. Language model generation

While most evaluations focus only on final answers, this framework introduces quantitative diagnostics for:

- Retrieval confidence
- Retrieval stability under perturbation
- Retrieval entropy
- Embedding robustness
- Answer variance
- Spectral gap
- Aggregated trust score

The goal is to make RAG systems measurably trustworthy.

---

## Project Structure

rag-metrics/
└── rag_metrics/
    ├── build_index.py
    ├── evaluate.py
    ├── pipeline/
    └── evaluation/

- pipeline/ → PDF ingestion, chunking, embeddings, FAISS indexing
- evaluation/ → Retrieval metrics, generation metrics, trust scoring
- Top-level scripts provide CLI access

---

## Installation

git clone https://github.com/yourusername/rag-metrics.git
cd rag-metrics

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

---

## Build the FAISS Index

python -m rag_metrics.build_index \
    --pdf rag_metrics/data/raw/sample.pdf \
    --output rag_metrics/data/processed

Arguments:

--pdf     Path to input PDF (relative to repository root)
--output  Directory for FAISS index and metadata (default: data/processed)

---

## Evaluate a Question

python -m rag_metrics.evaluate --question "Who is Hegel?"

Optional Flags:

--fast            Reduce robustness runs for faster execution
--plot            Display PCA embedding visualization
--answer-only     Print only the generated answer
--retrieval-only  Print only retrieval metrics

Example:

python -m rag_metrics.evaluate \
    --question "Who is Hegel?" \
    --fast \
    --plot

---

## Metrics

Retrieval Metrics:
- Confidence
- Stability
- Entropy

Generation Metrics:
- Answer Variance
- Spectral Gap
- Embedding Robustness

Trust Score:
An aggregated metric combining retrieval stability, entropy, and answer variance.

---

## Intended Use

This framework is designed for:

- RAG system diagnostics
- Robustness experimentation
- Trust-aware generative AI evaluation
- Research prototyping

---

## License

MIT License