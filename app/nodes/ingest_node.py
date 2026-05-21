from app.state.agent_state import AgentState
from app.vector_store.pinecone import index
from app.embeddings_model.sentence_transformer import embedding, bm25
import hashlib
import os
from dotenv import load_dotenv
import json
import pandas as pd
from langchain_core.documents import Document
import logging


# --------------- Loading environment variables --------------------
try:
    load_dotenv()
except Exception as e:
    raise RuntimeError("Failed to load environment variables")

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", 0))
if not EMBEDDING_DIM:
    raise ValueError("EMBEDDING_DIM not found in environment variables")

UPSERT_BATCH_SIZE = int(os.getenv("UPSERT_BATCH_SIZE", 100))
if not UPSERT_BATCH_SIZE:
    raise ValueError("UPSERT_BATCH_SIZE not found in environment variables")

BM25_CORPUS_PATH = "bm25_corpus.json"


# --------------- Generate hash key for chunks ---------------------
def get_file_hash(file_path: str) -> str:
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


# --------------- Check for duplicate chunks ---------------------
def is_already_ingested(file_hash: str) -> bool:
    result = index.fetch(ids=[f"{file_hash}-chunk-0"], namespace="documents")
    return bool(result.get("vectors"))


# --------------- BM25 Corpus Management ---------------------
def load_corpus() -> list[str]:
    if os.path.exists(BM25_CORPUS_PATH):
        with open(BM25_CORPUS_PATH, "r") as f:
            data = json.load(f)
        # ✅ FIX 1: Guarantee every element is a plain str, filter out None/empty
        return [str(item) for item in data if item is not None and str(item).strip()]
    return []


def save_corpus(corpus: list[str]):
    with open(BM25_CORPUS_PATH, "w") as f:
        json.dump(corpus, f)


def remove_from_bm25(filename: str):
    corpus = load_corpus()
    updated = [doc for doc in corpus if filename not in doc]
    save_corpus(updated)
    bm25.fit(updated)
    bm25.dump("bm25_params.json")


# --------------- Store embeddings + text in Pinecone ---------------------
def ingest_documents(state: AgentState) -> AgentState:
    try:
        path = state["path"]
        file_hash = get_file_hash(path)

        if is_already_ingested(file_hash):
            logging.info(f"Document '{path}' already ingested (hash: {file_hash}). Skipping.")
            return state

        df = pd.read_excel(path)
        df = df.fillna("")

        new_row_texts: list[str] = []
        for idx, row in df.iterrows():
            # ✅ FIX 2: Explicitly cast both col and val to str before building the text
            row_content = [
                f"{str(col)}: {str(val)}"
                for col, val in row.items()
                if str(val).strip()
            ]
            if row_content:
                new_row_texts.append(f"Row {idx + 1}: " + " | ".join(row_content))
            else:
                new_row_texts.append(f"Row {idx + 1}: [Empty Row]")

        # ✅ FIX 3: Final safety guard — ensure every entry is a non-empty str
        new_row_texts = [str(t) for t in new_row_texts if t and str(t).strip()]

        if not new_row_texts:
            logging.warning(f"No usable rows found in '{path}'. Skipping ingestion.")
            return state

        corpus = load_corpus()
        corpus.extend(new_row_texts)
        save_corpus(corpus)

        bm25.fit(corpus)
        bm25.dump("bm25_params.json")

        total_rows = len(new_row_texts)
        for i in range(0, total_rows, UPSERT_BATCH_SIZE):
            batch_texts = new_row_texts[i: i + UPSERT_BATCH_SIZE]

            dense_vectors = embedding.embed_documents(texts=batch_texts)
            sparse_vectors = bm25.encode_documents(batch_texts)

            vectors_to_upsert = []
            for j, (d_vec, s_vec) in enumerate(zip(dense_vectors, sparse_vectors)):
                global_idx = i + j
                vectors_to_upsert.append({
                    "id": f"{file_hash}-chunk-{global_idx}",
                    "values": d_vec,
                    "sparse_values": s_vec,
                    "metadata": {
                        "text": batch_texts[j],
                        "source": path,
                        "document_name": os.path.basename(path),
                        "document_hash": file_hash,
                        "user_id": state.get("user_id"),
                        "row_index": global_idx,
                    },
                })

            index.upsert(vectors=vectors_to_upsert, namespace="documents")

        logging.info(f"Successfully uploaded {total_rows} rows from '{path}'.")
        return state

    except Exception as e:
        logging.error(f"Error while uploading document '{path}': {e}")
        raise RuntimeError(f"Error while uploading document '{path}': {e}")