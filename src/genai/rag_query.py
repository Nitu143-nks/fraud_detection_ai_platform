"""
RAG Query module for fraud dataset.
Enhanced: parses retrieved chunks into DataFrames and extracts fraud insights dynamically.
"""
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import VDB_DIR
from sentence_transformers import SentenceTransformer
from src.utils.logger import get_logger
import chromadb
import pandas as pd
from io import StringIO

logger = get_logger("rag")

# Init embeddings + Chroma client
sbert = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=str(VDB_DIR))

COL_NAME = "fraud_docs_local"
try:
    coll = client.get_collection(name=COL_NAME)
    logger.info("Loaded Chroma collection: %s", COL_NAME)
except Exception:
    coll = None
    logger.warning("Chroma collection not found; run vectorstore_builder first.")


def retrieve_topk(query: str, k: int = 4):
    """Retrieve top-k chunks from Chroma."""
    if coll is None:
        return []

    q_emb = sbert.encode([query], convert_to_numpy=True)[0].tolist()
    res = coll.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    return [{"document": d, "metadata": m} for d, m in zip(docs, metas)]


def safe_parse_csv(doc: str):
    """Try parsing a CSV string into DataFrame with headers."""
    try:
        df = pd.read_csv(StringIO(doc))
        # Ensure required cols exist
        if {"Class", "Amount"}.issubset(df.columns):
            return df
        return None
    except Exception:
        return None


def analyze_chunks(hits):
    """Convert docs into DataFrames and compute fraud insights."""
    dfs = [safe_parse_csv(h["document"]) for h in hits]
    dfs = [d for d in dfs if d is not None]
    if not dfs:
        return None

    df_all = pd.concat(dfs, ignore_index=True)
    insights = {}

    # Fraud ratio
    if "Class" in df_all.columns:
        fraud_ratio = df_all["Class"].mean()
        insights["fraud_ratio"] = fraud_ratio

        # Amount patterns
        fraud_amounts = df_all.loc[df_all["Class"] == 1, "Amount"]
        if not fraud_amounts.empty:
            insights["fraud_amount_mean"] = fraud_amounts.mean()
            insights["fraud_amount_min"] = fraud_amounts.min()
            insights["fraud_amount_max"] = fraud_amounts.max()

    # Feature deviations
    if "Class" in df_all.columns:
        fraud_means = df_all[df_all["Class"] == 1].mean(numeric_only=True)
        legit_means = df_all[df_all["Class"] == 0].mean(numeric_only=True)
        diffs = (fraud_means - legit_means).abs().sort_values(ascending=False)
        insights["top_features"] = diffs.head(5).to_dict()

    return insights


def synthesize_local(query: str, k: int = 4):
    """Retrieve + analyze dataset chunks."""
    hits = retrieve_topk(query, k=k)
    if not hits:
        return {"query": query, "summary": "No retrieved docs.", "hits": []}

    insights = analyze_chunks(hits)

    if not insights:
        return {
            "query": query,
            "summary": "Retrieved docs, but no usable data (missing headers).",
            "hits": hits,
        }

    # Build summary dynamically
    summary_lines = []
    if "fraud_ratio" in insights:
        summary_lines.append(f"Fraud ratio in retrieved data: {insights['fraud_ratio']:.2%}")

    if "fraud_amount_mean" in insights:
        summary_lines.append(
            f"Fraudulent transactions range from ${insights['fraud_amount_min']:.2f} "
            f"to ${insights['fraud_amount_max']:.2f}, avg ~${insights['fraud_amount_mean']:.2f}."
        )

    if "top_features" in insights:
        top_feats = ", ".join(
            [f"{f} (Δ={v:.2f})" for f, v in insights["top_features"].items()]
        )
        summary_lines.append(f"Top deviating features: {top_feats}")

    return {"query": query, "summary": "\n".join(summary_lines), "hits": hits}
