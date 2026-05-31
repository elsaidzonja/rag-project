import streamlit as st
import requests
import json
import time

st.set_page_config(page_title="RAG System", layout="wide")
st.title("🔍 Local RAG System")

# Sidebar for metrics
with st.sidebar:
    st.header("⚡ Performance Metrics")
    retrieval_placeholder = st.empty()
    generation_placeholder = st.empty()
    retrieval_placeholder.metric("Retrieval Latency", "— ms")
    generation_placeholder.metric("Generation Latency", "— ms")

query = st.text_input("Ask a question:", placeholder="What is a vector database?")

if st.button("Ask") and query:
    st.markdown("### Answer:")
    answer_placeholder = st.empty()
    answer_text = ""
    gen_start = time.time()

    with requests.post(
        "http://localhost:8000/query",
        json={"question": query},
        stream=True
    ) as response:
        for line in response.iter_lines():
            if line:
                line = line.decode("utf-8").replace("data: ", "")
                try:
                    data = json.loads(line)

                    if "retrieval_ms" in data:
                        retrieval_placeholder.metric(
                            "Retrieval Latency",
                            f"{data['retrieval_ms']} ms"
                        )
                    if "token" in data:
                        answer_text += data["token"]
                        answer_placeholder.markdown(answer_text)

                except json.JSONDecodeError:
                    pass

    gen_ms = round((time.time() - gen_start) * 1000, 2)
    generation_placeholder.metric("Generation Latency", f"{gen_ms} ms")