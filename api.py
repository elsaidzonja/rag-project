#!/usr/bin/env python
# coding: utf-8

# In[1]:


from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import time
from rag_pipeline import retrieve_and_rerank, generate_streaming
from tracer import create_trace

app = FastAPI()

class QueryRequest(BaseModel):
    question: str

@app.post("/query")
def query(req: QueryRequest):
    trace = create_trace(req.question)
    chunks, retrieval_ms = retrieve_and_rerank(req.question, trace)

    def stream():
        # Send timing metadata as first line
        import json
        yield f"data: {json.dumps({'retrieval_ms': retrieval_ms})}\n\n"
        for token in generate_streaming(req.question, chunks, trace):
            yield f"data: {json.dumps({'token': token})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


# In[ ]:




