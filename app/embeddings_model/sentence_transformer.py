from langchain_huggingface import HuggingFaceEmbeddings 
from pinecone_text.sparse import BM25Encoder
import os

#---------------Initializing the embedding model---------------------
try:
    print("Loading Embeddings model")
    embedding = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={"device": "cpu"},  # or "cuda"
        encode_kwargs={"normalize_embeddings": True}
    )
    bm25 = BM25Encoder()
    if os.path.exists('bm25_params.json'):
        bm25.load('bm25_params.json')
        print("BM25 loaded from fitted corpus params")
    else:
        bm25 = BM25Encoder.default()
        print("bm25_params.json not found — using default MS MARCO params")
    print("Embeddings model loaded successfully")
except Exception as e:
    raise RuntimeError(f"Failed to load embedding models: {e}")
