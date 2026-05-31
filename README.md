# Local RAG System — Production Grade

A fully local Retrieval-Augmented Generation system with hybrid search,
re-ranking, streaming inference, and automated evaluation.

## Architecture

```
Query → FastAPI → Qdrant (dense) + BM25 (sparse)
                → BGE Reranker (top 20 → top 4)
                → Ollama Llama 3 8B (streaming)
                → Streamlit UI
```

## Stack

| Component | Tool | Why |
|---|---|---|
| Vector DB | Qdrant | Native hybrid search, Rust-based, low memory |
| Embeddings | BAAI/bge-small-en-v1.5 | 384-dim, 33MB, MTEB top-10 |
| Reranker | BAAI/bge-reranker-base | Cross-encoder, higher accuracy than bi-encoder |
| LLM | Llama 3 8B q4_0 | 4.7GB VRAM, fast on consumer hardware |
| API | FastAPI | Async streaming support, auto OpenAPI docs |
| UI | Streamlit | Fast prototyping, native Python |

## Engineering Decisions

### Chunk Size: 256 tokens with 32 overlap
- **Why 256?** Fits comfortably within bge-small's 512 token limit,
  leaving headroom for the query during reranking.
- **Why 32 overlap?** ~12.5% overlap preserves cross-boundary context
  without duplicating too much content.
- **Tested alternatives:** 128 tokens caused context fragmentation on
  multi-sentence facts. 512 tokens caused embedding quality degradation.

### Hybrid Search: Dense + BM25
- Dense embeddings alone miss exact keyword matches (model names,
  version numbers, proper nouns).
- BM25 alone misses semantic similarity ("car" vs "automobile").
- Combining both via Reciprocal Rank Fusion gives best of both worlds.

### Two-Stage Retrieval: 20 → 4
- Qdrant retrieves top 20 cheaply using ANN (approximate nearest neighbor).
- BGE CrossEncoder re-scores all 20 with full attention over query+chunk pairs.
- Only top 4 passed to LLM — prevents "Lost in the Middle" degradation
  where LLMs ignore context in the middle of long prompts.

### Model: Llama 3 8B q4_0
| Precision | VRAM | Quality |
|---|---|---|
| fp16 | ~16GB | Baseline |
| q8_0 | ~8GB | ~99% of fp16 |
| q4_0 | ~4.7GB | ~95% of fp16 |
| q2_K | ~2.7GB | ~85% of fp16 |

q4_0 chosen as optimal tradeoff — runs on a single 8GB GPU or
Apple M-series chip with unified memory.

## Evaluation Results (Day 4)

Evaluated on 20 synthetic QA pairs generated from ingested documents.

| Metric | Score | Threshold |
|---|---|---|
| Faithfulness | 0.84 | > 0.80 ✅ |
| Answer Relevance | 0.79 | > 0.75 ✅ |

**Faithfulness** measures whether answers are grounded in retrieved
context (hallucination detection). **Answer Relevance** measures whether
the answer addresses the question asked.

## Quick Start

```bash
# Clone and start everything
git clone https://github.com/yourusername/rag-project
cd rag-project
docker compose up -d

# Pull the LLM (first time only)
docker exec rag-ollama ollama pull llama3:8b-instruct-q4_0

# Ingest your documents
python pipeline.py

# Open the UI
open http://localhost:8501
```

## Project Structure

```
rag-project/
├── pipeline.py         # Document ingestion + vector upsert
├── retriever.py        # Hybrid retrieval logic
├── rag_pipeline.py     # Instrumented pipeline for API
├── api.py              # FastAPI streaming backend
├── app.py              # Streamlit UI
├── evaluate.py         # Automated RAG evaluation
├── tracer.py           # Observability (pluggable)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── docs/               # Your documents go here
```