
import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

st.title("Fraud AI Copilot — Local RAG Demo")

VDB = "../vectorstore/chroma_local"
sbert = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=VDB))
coll = client.get_collection(name="fraud_docs_local")

def retrieve_local(q, k=4):
    q_emb = sbert.encode([q])[0].tolist()
    res = coll.query(query_embeddings=[q_emb], n_results=k, include=["documents","metadatas","ids"])
    return [{"id": did, "meta": meta, "doc": doc} for doc, meta, did in zip(res["documents"][0], res["metadatas"][0], res["ids"][0])]

query = st.text_input("Ask about fraud patterns or transaction (natural language):")
k = st.slider("Top-k chunks", 1, 10, 4)
if st.button("Retrieve"):
    with st.spinner("Searching..."):
        hits = retrieve_local(query, k=k)
    for h in hits:
        st.write(f"Chunk: {h['id']}, rows: {h['meta']['start_idx']}-{h['meta']['end_idx']}")
        st.text(h["doc"][:800])
    st.success("Done. Use notebook for full synthesis.")
