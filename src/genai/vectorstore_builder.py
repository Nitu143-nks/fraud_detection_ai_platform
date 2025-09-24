# src/genai/vectorstore_builder.py
"""
Builds a local Chroma vectorstore from the processed fraud dataset.
Each chunk of rows is turned into a textual doc (with preview) and embedded with SBERT.
"""

from src.config import PROCESSED_DIR, VDB_DIR, CHUNK_SIZE
from src.utils.logger import get_logger
from sentence_transformers import SentenceTransformer
import chromadb
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict

logger = get_logger("vectorstore_builder")


def build_vectorstore(
    embedding_model: str = "all-MiniLM-L6-v2",
    chunk_size: int = CHUNK_SIZE,
    batch_insert: int = 2000,
    batch_embed: int = 512,
    collection_name: str = "fraud_docs_local"
) -> bool:
    """
    Builds and persists a Chroma vectorstore from the processed dataset.

    Args:
        embedding_model (str): SBERT model to use for embeddings.
        chunk_size (int): Number of rows per chunk when splitting the CSV.
        batch_insert (int): Batch size for inserting into vectorstore.
        batch_embed (int): Batch size for encoding embeddings.
        collection_name (str): Name of the Chroma collection.

    Returns:
        bool: True if completed successfully.
    """
    csv_path = PROCESSED_DIR / "processed_creditcard.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed CSV not found: {csv_path}")

    # Load dataset
    df = pd.read_csv(csv_path)
    n_rows = len(df)
    logger.info("📂 Loaded processed df %s with %d rows", csv_path, n_rows)

    # Create textual docs + metadata
    docs: List[str] = []
    metadatas: List[Dict] = []
    ids: List[str] = []

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = df.iloc[start:end]
        preview = chunk.head(5).to_csv(index=False)  # small preview of the chunk
        doc = f"rows {start}-{end - 1} | preview:\n{preview}"

        docs.append(doc)
        metadatas.append({
            "start_idx": int(start),
            "end_idx": int(end - 1),
            "chunk_id": int(start // chunk_size)
        })
        ids.append(str(start // chunk_size))

    # Compute embeddings (PyTorch only, avoids TensorFlow/Keras issues)
    logger.info("🧠 Loading embedding model: %s", embedding_model)
    sbert = SentenceTransformer(embedding_model, device="cpu")  # change to "cuda" if GPU available

    logger.info("⚡ Computing embeddings (%d docs, batch=%d)...", len(docs), batch_embed)
    embeddings = []
    for i in range(0, len(docs), batch_embed):
        batch_docs = docs[i:i + batch_embed]
        emb = sbert.encode(
            batch_docs,
            convert_to_numpy=True,
            show_progress_bar=False,
            device="cpu"  # ensures no TF backend call
        )
        embeddings.append(emb)
    embeddings = np.vstack(embeddings)
    logger.info("✅ Embeddings shape: %s", embeddings.shape)

    # Init Chroma persistent client
    VDB_DIR.mkdir(exist_ok=True, parents=True)
    client = chromadb.PersistentClient(path=str(VDB_DIR))

    # Get or create collection
    try:
        coll = client.get_collection(name=collection_name)
        logger.info("📌 Using existing collection: %s", collection_name)
    except Exception:
        coll = client.create_collection(name=collection_name)
        logger.info("🆕 Created new collection: %s", collection_name)

    # Insert docs in safe batches
    for i in range(0, len(docs), batch_insert):
        j = min(i + batch_insert, len(docs))
        coll.add(
            documents=docs[i:j],
            metadatas=metadatas[i:j],
            ids=ids[i:j],
            embeddings=embeddings[i:j].tolist()
        )
        logger.info("📥 Inserted documents %d - %d", i, j)

    # Persist DB
    client.persist()
    logger.info("🎉 Vectorstore built and persisted at %s", VDB_DIR)
    return True


if __name__ == "__main__":
    build_vectorstore()
