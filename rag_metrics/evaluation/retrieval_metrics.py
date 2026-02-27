# evaluation/retrieval_metrics.py

import numpy as np
from .operators import R
from .rag_core import generate_paraphrases


def retrieval_confidence(distances):
    """
    Gap between top-1 and top-2.
    """
    if len(distances) < 2:
        return 1.0
    return float(distances[1] - distances[0])


def retrieval_stability(question, k=3, n=5):
    """
    Stability of retrieval operator under paraphrases.
    """

    _, _, base_indices = R(question, k)
    paraphrases = generate_paraphrases(question, n=n)

    overlaps = []

    for q in paraphrases:
        _, _, new_indices = R(q, k)
        overlap = len(set(base_indices).intersection(set(new_indices))) / k
        overlaps.append(overlap)

    return float(np.mean(overlaps))


def retrieval_entropy(distances, temperature=1.0):
    """
    Entropy of softmax(-distance).
    Measures retrieval ambiguity.
    """
    distances = np.array(distances)

    scores = -distances / temperature
    probs = np.exp(scores) / np.sum(np.exp(scores))

    entropy = -np.sum(probs * np.log(probs + 1e-12))
    return float(entropy)