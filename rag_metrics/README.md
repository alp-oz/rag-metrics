 Trust-Aware RAG Evaluation

**RAG-Metrics** is a structured evaluation framework for Retrieval-Augmented Generation (RAG) pipelines.  
It provides **retrieval confidence, grounding, robustness, and trust metrics**, along with **visualizations** to inspect embeddings and answer stability.

---

## 📦 Project Structure


trust-aware-rag/
│
├── data/
│ ├── raw/ # Original documents (PDFs, text)
│ └── processed/ # FAISS index and metadata
│ ├── faiss_index.idx
│ └── metadata.json
│
└── rag_metrics/
├── pipeline/
│ ├── embeddings.py
│ ├── chunking.py
│ ├── index.py
│ └── build_index.py
│
└── evaluation/
├── evaluate.py
├── rag_core.py
├── visualization.py
├── robustness.py
├── generation_metrics.py
├── retrieval_metrics.py
└── operators.py


---

## ⚡ Features

- **Text retrieval** via FAISS  
- **Model answer generation** via OpenAI LLM (`gpt-4o-mini`)  
- **Metrics**:
  - Retrieval confidence  
  - Retrieval stability  
  - Retrieval entropy  
  - Embedding perturbation robustness  
  - Answer variance & spectral gap  
  - Overall trust score  
- **Visualization**:
  - PCA of question + retrieved chunks  
  - Optional robustness cloud of perturbed answers  
- **CLI Flags**:
  - `--retrieval-only` → compute only retrieval metrics  
  - `--answer-only` → generate answer but skip full evaluation  
  - `--plot` → show PCA + robustness cloud  
  - `--fast` → reduce robustness perturbation runs for faster evaluation  

---

## 🛠 Setup

1. Create and activate virtual environment:

```bash
python -m venv venv311
source venv311/bin/activate

Install dependencies:

pip install -r requirements.txt

Set OpenAI API key:

export OPENAI_API_KEY="your_api_key_here"
📄 Indexing Documents

Build FAISS index from PDF(s):

python -m rag_metrics.pipeline.build_index --pdf data/raw/sample.pdf

Outputs:

data/processed/faiss_index.idx

data/processed/metadata.json

📝 Evaluation / CLI Usage

Run a question:

python -m rag_metrics.evaluation.evaluate \
    --question "Who is Hegel?" \
    --plot
Flags

--retrieval-only → only compute retrieval metrics

--answer-only → generate answer, skip evaluation metrics

--plot → show PCA + robustness cloud

--fast → run fewer robustness perturbations

📊 Visualization

Question: blue dot

Retrieved chunks: green dots

Answer: red dot with black edge

Embedding perturbation robustness cloud: semi-transparent red dots

🔬 Notes

Robustness is computed via embedding perturbations, no LLM paraphrases → faster evaluation

Metrics are safe even with empty paraphrase list

PCA visualizations help inspect geometric stability of answers

🧠 Background

Designed by Alperen Özdemir, PhD in Applied Mathematics.
Goal: move RAG evaluation from heuristics to principled, geometrically-informed metrics.

📌 References

FAISS: https://github.com/facebookresearch/faiss

OpenAI API: https://platform.openai.com/docs

RAG evaluation concepts: retrieval confidence, robustness, intrinsic dimensionality, spectral metrics.