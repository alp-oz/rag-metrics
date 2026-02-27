# evaluation/generation_metrics.py
import numpy as np
from .rag_core import embed_query
from sklearn.metrics import pairwise_distances

def answer_variance(answer, paraphrase_answers):
    embeddings = [np.array(embed_query(answer), dtype=np.float32)]
    for pa in paraphrase_answers:
        embeddings.append(np.array(embed_query(pa), dtype=np.float32))
    if len(embeddings) <= 1:
        return 0.0
    A = np.stack(embeddings)
    cov = np.cov(A.T)
    return float(np.trace(cov))

def answer_spectral_gap(answer, paraphrase_answers):
    embeddings = [np.array(embed_query(answer), dtype=np.float32)]
    for pa in paraphrase_answers:
        embeddings.append(np.array(embed_query(pa), dtype=np.float32))
    if len(embeddings) <= 1:
        return 0.0
    A = np.stack(embeddings)
    cov = np.cov(A.T)
    try:
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.sort(eigvals)[::-1]
        gap = eigvals[0] - eigvals[1] if len(eigvals) > 1 else 0.0
        return float(gap)
    except np.linalg.LinAlgError:
        return 0.0