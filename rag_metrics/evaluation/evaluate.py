# rag_metrics/evaluation/evaluate.py

import argparse
import numpy as np
from .rag_core import embed_query
from .operators import R, G, A
from .retrieval_metrics import retrieval_confidence, retrieval_stability, retrieval_entropy
from .generation_metrics import answer_variance, answer_spectral_gap
from .trust import trust_score
from .robustness import compute_embedding_robustness
from .visualization import plot_pca


def evaluate(
    question,
    k=3,
    plot=False,
    robustness_runs=5,
    answer_only=False,
    retrieval_only=False
):
    # -----------------------------
    # Retrieval
    # -----------------------------
    chunks, distances, indices = R(question, k)

    print("\nQUESTION:")
    print(question)

    # -----------------------------
    # Retrieval Metrics
    # -----------------------------
    confidence = retrieval_confidence(distances)
    stability = retrieval_stability(question, k=k, n=robustness_runs)
    entropy = retrieval_entropy(distances)

    print("\nRETRIEVAL REPORT")
    print("----------------")
    print(f"Confidence: {confidence:.3f}")
    print(f"Stability: {stability:.3f}")
    print(f"Entropy: {entropy:.3f}")

    if retrieval_only:
        return

    # -----------------------------
    # Generate Answer
    # -----------------------------
    answer = G(question, chunks)
    print("\nMODEL ANSWER:")
    print(answer)

    if answer_only:
        return

    # -----------------------------
    # Compute Embeddings Once
    # -----------------------------
    answer_emb = np.array(embed_query(answer), dtype=np.float32)

    # -----------------------------
    # Embedding Perturbation Robustness
    # -----------------------------
    robustness = compute_embedding_robustness(
        question=question,
        answer=answer,
        k=k,
        runs=robustness_runs,
        sigma=0.01
    )

    # -----------------------------
    # Generation Metrics (safe for empty paraphrase list)
    # -----------------------------
    variance = answer_variance(answer, [])
    spectral_gap = answer_spectral_gap(answer, [])

    # -----------------------------
    # Trust Score
    # -----------------------------
    trust = trust_score(
        retrieval_stability=stability,
        retrieval_entropy=entropy,
        answer_variance=variance
    )

    # -----------------------------
    # Print Evaluation Report
    # -----------------------------
    print("\nEVALUATION REPORT")
    print("-----------------")
    print(f"Grounding / Confidence: {confidence:.3f}")
    print(f"Retrieval Stability: {stability:.3f}")
    print(f"Retrieval Entropy: {entropy:.3f}")
    print(f"Embedding Perturbation Robustness: {robustness:.3f}")
    print(f"Answer Variance: {variance:.3f}")
    print(f"Answer Spectral Gap: {spectral_gap:.3f}")
    print(f"Overall Trust Score: {trust:.3f}")

    # -----------------------------
    # Visualization
    # -----------------------------
    if plot:
        plot_pca(
            question=question,
            retrieved_chunks=chunks,
            answer=answer,
            perturb_runs=robustness_runs,
            sigma=0.01
        )


# -----------------------------
# CLI Entry Point
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate a RAG query")
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--answer-only", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")

    args = parser.parse_args()
    runs = 1 if args.fast else 5

    evaluate(
        question=args.question,
        plot=args.plot,
        robustness_runs=runs,
        answer_only=args.answer_only,
        retrieval_only=args.retrieval_only
    )


if __name__ == "__main__":
    main()