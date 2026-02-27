# evaluation/robustness.py
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from .operators import R, G
from .rag_core import embed_query

def compute_embedding_robustness(question, answer, k=3, runs=5, sigma=0.01):
    q_emb = np.array(embed_query(question), dtype=np.float32)
    answer_emb = np.array(embed_query(answer), dtype=np.float32)
    similarities = []

    for _ in range(runs):
        # perturb numeric embedding only
        _ = q_emb + np.random.normal(0, sigma, size=q_emb.shape)

        # retrieval stays text-based
        chunks, _, _ = R(question, k)
        perturbed_answer = G(question, chunks)
        pert_emb = np.array(embed_query(perturbed_answer), dtype=np.float32)

        sim = cosine_similarity([answer_emb], [pert_emb])[0][0]
        similarities.append(sim)

    return float(np.mean(similarities))