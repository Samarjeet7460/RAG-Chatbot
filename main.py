import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from app.vector_store.pinecone import index
from app.graph.agent_graph import AgentGraph
from app.state.agent_state import AgentState
from app.nodes.ingest_node import get_file_hash, remove_from_bm25

app = FastAPI(title="Document QnA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DOCS_DIR = "docs"
os.makedirs(BASE_DOCS_DIR, exist_ok=True)

USER_ID = "12345"


# ---------- Schemas ----------
class UploadResponse(BaseModel):
    message: str
    document: str
    path: str 


class ChatRequest(BaseModel):
    question: str
    path: Optional[str] = None  


class ChatResponse(BaseModel):
    status: int
    answer: str
    iterations: int
    thread_id: str
    new_query: str
    path: str


class DocumentItem(BaseModel):
    filename: str
    source: str
    chunk_count: int


class DocumentsListResponse(BaseModel):
    documents: List[DocumentItem]
    total_documents: int


# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)):
    if file.content_type != "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
        raise HTTPException(status_code=415, detail="Only Excel (.xlsx) files are supported.")

    save_path = os.path.join(BASE_DOCS_DIR, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())

    try:
        rag = AgentGraph()
        ingest_state: AgentState = {
            "messages": [],
            "user_id": USER_ID,
            "path": save_path,
            "query": "",
            "new_query": "",
            "docs": [],
            "needs_retrieval": False,
            "is_sufficient": False,
            "iterations": 0,
            "max_iterations": 5,
            "final_answer": "",
        }
        rag.ingest_documents(ingest_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return UploadResponse(
        message="Document ingested successfully.",
        document=file.filename,
        path=save_path,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    thread_id = str(uuid.uuid4())

    try:
        rag = AgentGraph()
        result = rag.output_result(
            question=request.question,
            user_id=USER_ID,
            thread_id=thread_id,
            save_path=request.path or "",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {str(e)}")

    return ChatResponse(
        status=200,
        answer=result["final_answer"],
        iterations=result["iterations"],
        thread_id=thread_id,
        new_query=result["new_query"],
        path=result["path"],
    )


@app.get("/documents", response_model=DocumentsListResponse)
def list_user_documents():
    try:
        results = index.query(
            vector=[0] * int(os.getenv("EMBEDDING_DIM", 384)),
            filter={"user_id": {"$eq": USER_ID}},
            top_k=10000,
            namespace="documents",
            include_metadata=True,
        )

        documents_dict = {}

        if results.matches:
            for match in results.matches:
                metadata = match.metadata or {}  
                source = metadata.get("source", "unknown")

                if source not in documents_dict:
                    filename = os.path.basename(source)
                    documents_dict[source] = {
                        "source": source,
                        "filename": filename,
                        "chunk_count": 0,
                    }

                documents_dict[source]["chunk_count"] += 1

        documents_list = [
            DocumentItem(
                filename=doc["filename"],
                source=doc["source"],
                chunk_count=doc["chunk_count"],
            )
            for doc in documents_dict.values()
        ]

        return DocumentsListResponse(
            documents=documents_list,
            total_documents=len(documents_list),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve documents: {str(e)}")


@app.delete("/delete")
def delete_documents(path: str = Query(...)):
    try:
        index.delete(
            namespace="documents",
            filter={
                "user_id": {"$eq": USER_ID},
                "source": {"$eq": path},
            },
        )

        remove_from_bm25(filename=os.path.basename(path))
        return {"status": "success", "message": "Document deleted successfully"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete failed: {str(e)}")