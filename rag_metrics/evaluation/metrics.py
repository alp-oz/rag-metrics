# evaluation/metrics.py

import numpy as np
from ..pipeline.embeddings import embed_query


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def compute_grounding_score(answer, context):
    answer_emb = embed_query(answer)
    context_emb = embed_query(context)
    return cosine_similarity(answer_emb, context_emb)


def get_retrieval_confidence(distances, threshold_gap=0.05, max_distance=1.5):
    if len(distances) < 2:
        return "UNKNOWN", "Not enough neighbors."

    top1, top2 = distances[0], distances[1]
    gap = top2 - top1

    if top1 > max_distance:
        return "WEAK", "Top distance too large."
    elif gap < threshold_gap:
        return "LOW", "Top two results too close."
    else:
        return "HIGH", "Clear separation."
