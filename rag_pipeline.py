import time
import json
import requests
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder

embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("BAAI/bge-reranker-base")
client = QdrantClient("localhost", port=6333)

def retrieve_and_rerank(query: str, trace=None):
    start = time.time()
    q_vec = embedder.encode([query])[0].tolist()
    results = client.query_points(
        collection_name="docs",
        query=q_vec,
        limit=20
    ).points
    candidates = [r.payload["text"] for r in results]
    pairs = [[query, chunk] for chunk in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, candidates), reverse=True)
    top_chunks = [chunk for _, chunk in ranked[:4]]
    retrieval_ms = round((time.time() - start) * 1000, 2)
    return top_chunks, retrieval_ms

def generate_streaming(query: str, context_chunks: list, trace=None):
    context = "\n\n".join(context_chunks)
    prompt = f"""Use only the context below to answer the question.
If the answer is not in the context, say I don't know.

Context:
{context}

Question: {query}
Answer:"""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3:8b-instruct-q4_0", "prompt": prompt, "stream": True},
        stream=True
    )
    for line in response.iter_lines():
        if line:
            chunk = json.loads(line)
            token = chunk.get("response", "")
            yield token
