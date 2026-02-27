# evaluation/visualization.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .rag_core import embed_query

def plot_pca(question, retrieved_chunks, answer=None, perturb_runs=0, sigma=0.01):
    """
    Plots PCA of the question + retrieved chunks.
    Optionally adds a robustness cloud for the answer embeddings.
    
    Args:
        question (str)
        retrieved_chunks (list of str)
        answer (str): model answer
        perturb_runs (int): number of perturbations for robustness cloud
        sigma (float): std dev for embedding perturbation
    """
    # Embed question
    q_emb = np.array(embed_query(question), dtype=np.float32)
    
    # Embed chunks
    chunk_embs = [np.array(embed_query(chunk), dtype=np.float32) for chunk in retrieved_chunks]
    
    # Base embeddings for PCA: question + chunks
    X = np.array([q_emb] + chunk_embs)

    # Optional: add answer perturbations for robustness cloud
    cloud_embs = []
    if answer is not None and perturb_runs > 0:
        ans_emb = np.array(embed_query(answer), dtype=np.float32)
        for _ in range(perturb_runs):
            perturbed_emb = ans_emb + np.random.normal(0, sigma, size=ans_emb.shape)
            cloud_embs.append(perturbed_emb)
        X = np.vstack([X] + [cloud_embs])

    # PCA to 2D
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    plt.figure(figsize=(8,6))

    # Plot question
    plt.scatter(X_2d[0,0], X_2d[0,1], color='blue', label='Question', s=100)
    plt.text(X_2d[0,0], X_2d[0,1], "Question", fontsize=9)

    # Plot chunks
    for i in range(1, len(chunk_embs)+1):
        plt.scatter(X_2d[i,0], X_2d[i,1], color='green', label='Chunk' if i==1 else "", s=80)
        plt.text(X_2d[i,0], X_2d[i,1], f"Chunk {i}", fontsize=9)

    # Plot robustness cloud
    if cloud_embs:
        n_chunks = len(chunk_embs) + 1
        cloud_2d = X_2d[n_chunks:]
        plt.scatter(cloud_2d[:,0], cloud_2d[:,1], color='red', alpha=0.5, label='Answer robustness cloud', s=40)

        # Optional: mark original answer
        plt.scatter(X_2d[n_chunks,0], X_2d[n_chunks,1], color='red', edgecolor='black', s=100, label='Answer')
        plt.text(X_2d[n_chunks,0], X_2d[n_chunks,1], "Answer", fontsize=9)

    plt.title("PCA: Question + Retrieved Chunks + Robustness Cloud")
    plt.legend()
    plt.grid(True)
    plt.show()