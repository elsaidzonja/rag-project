from langfuse import Langfuse

langfuse = Langfuse(
    secret_key="sk-lf-your-secret-key",
    public_key="pk-lf-your-public-key",
    host="http://localhost:3000"
)

def create_trace(query: str):
    return langfuse.start_trace(name="rag-query", input={"query": query})