# evaluation/trust.py


def trust_score(
    retrieval_stability,
    retrieval_entropy,
    answer_variance
):
    """
    Example geometric trust functional.
    """

    return (
        retrieval_stability
        * (1.0 / (1.0 + retrieval_entropy))
        * (1.0 / (1.0 + answer_variance))
    )