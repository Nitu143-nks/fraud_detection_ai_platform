
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uvicorn

app = FastAPI()
VDB = "../vectorstore/chroma_local"
sbert = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=VDB))
coll = client.get_collection(name="fraud_docs_local")

class Query(BaseModel):
    q: str
    k: int = 4

@app.post("/ask")
def ask(query: Query):
    q_emb = sbert.encode([query.q])[0].tolist()
    res = coll.query(query_embeddings=[q_emb], n_results=query.k, include=["documents","metadatas","ids"])
    hits = [{"id": did, "meta": meta, "doc": doc[:1000]} 
            for doc, meta, did in zip(res["documents"][0], res["metadatas"][0], res["ids"][0])]
    return {"query": query.q, "hits": hits}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
