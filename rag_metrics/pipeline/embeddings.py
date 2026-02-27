# embeddings.py
import os
from typing import List, Dict
from dotenv import load_dotenv
import openai
from openai import OpenAI

# Load API key
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# -------------------------------
# 1️⃣ Embed multiple documents
# -------------------------------
def embed_documents(chunks: List[Dict]) -> List[Dict]:
    """
    Generate embeddings for a list of document chunks using OpenAI >=1.0 API.
    
    Each chunk should have at least:
        {"text": "..."}
    "metadata" is optional.
    """
    embedded_chunks = []

    for chunk in chunks:
        text = chunk["text"]
        metadata = chunk.get("metadata", {})  # <- optional metadata

        # Generate embedding
        response = openai.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        embedding_vector = response.data[0].embedding

        embedded_chunks.append({
            "text": text,
            "embedding": embedding_vector,
            "metadata": metadata
        })

    return embedded_chunks

# -------------------------------
# 2️⃣ Embed a single query
# -------------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def embed_query(text: str):
    """
    Generate embedding for a single text query.
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding