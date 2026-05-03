import os
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv



#---------------Loading environment variables---------------------
try:
    load_dotenv()
except Exception as e:
    raise RuntimeError(f"Failed to load environment variables")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in environment variables")

INDEX_NAME = os.getenv("INDEX_NAME")
if not INDEX_NAME:
    raise ValueError("INDEX_NAME not found in environment variables")

EMBEDDING_DIM = os.getenv("EMBEDDING_DIM")
if not EMBEDDING_DIM:
    raise ValueError("EMBEDDING_DIM not found in environment variables")


#---------------Creating a index in Pinecone---------------------
try:
    pc = Pinecone(api_key=PINECONE_API_KEY)
    if not pc.has_index(INDEX_NAME):
        pc.create_index(
            name=INDEX_NAME,
            dimension=int(EMBEDDING_DIM),
            metric="dotproduct",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(INDEX_NAME)
except Exception as e:
    raise RuntimeError(f"Failed to initialize Pinecone index: {e}") from e