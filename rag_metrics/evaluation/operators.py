# evaluation/operators.py

from .rag_core import retrieve_top_k, generate_answer


def R(question, k=3):
    """
    Retrieval operator.
    Maps question -> (context, distances, indices)
    """
    return retrieve_top_k(question, k)


def G(question, context):
    """
    Generation operator.
    Maps (question, context) -> answer
    """
    return generate_answer(context, question)


def A(question, k=3):
    """
    Full RAG operator: A = G ∘ R
    """
    context, distances, indices = R(question, k)
    answer = G(question, context)
    return answer, context, distances, indices