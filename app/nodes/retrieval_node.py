from app.state.agent_state import AgentState
from app.embeddings_model.sentence_transformer import embedding, bm25
from app.vector_store.pinecone import index
from app.reranker.bge_reranker import rerank
import logging

# ── Constants ────────────────────────────────────────────────────────────────
EMBEDDING_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_ALPHA = 0.5
INITIAL_TOP_K = 15
RERANK_TOP_K = 10


# ── Helpers ──────────────────────────────────────────────────────────────────
def _resolve_query(state: AgentState) -> str | None:
    """Return the most refined available query, using explicit None checks."""
    for key in ("refined_query", "new_query", "query"):
        value = state.get(key)
        if value is not None:
            return value
    messages = state.get("messages")
    if messages:
        return messages[-1].content
    return None


def _validate_alpha(alpha: float) -> None:
    if not isinstance(alpha, (int, float)) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be a float in [0.0, 1.0], got {alpha!r}")


def _encode_sparse(query: str) -> dict:
    raw_sparse = bm25.encode_queries([query])[0]
    if "indices" not in raw_sparse or "values" not in raw_sparse:
        raise ValueError(f"Unexpected BM25 output format: {raw_sparse}")
    return raw_sparse


# ── Retrieve Node ─────────────────────────────────────────────────────────────
def retrieve(state: AgentState) -> dict:

    iterations = state.get("iterations", 0)

    try:
        query = _resolve_query(state)
        if not query:
            raise ValueError("No query found in state.")

        alpha = state.get("alpha", DEFAULT_ALPHA)
        _validate_alpha(alpha)

    except (ValueError, TypeError) as e:
        logging.warning(f"Retrieval input validation failed: {e}")
        return {
            "docs": [],
            "iterations": iterations,
            "retrieval_error": str(e),
        }

    # ── 2. Encode ─────────────────────────────────────────────────────────────
    try:
        dense_query = embedding.embed_query(EMBEDDING_INSTRUCTION + query)
        raw_sparse = _encode_sparse(query)

        scaled_dense = [v * alpha for v in dense_query]
        scaled_sparse = {
            "indices": raw_sparse["indices"],
            "values": [v * (1 - alpha) for v in raw_sparse["values"]],
        }

    except Exception:
        logging.exception("Encoding failed in retrieve node")
        raise

    # ── 3. Query index ────────────────────────────────────────────────────────
    try:
        result = index.query(
            vector=scaled_dense,
            sparse_vector=scaled_sparse,
            top_k=INITIAL_TOP_K,
            include_metadata=True,
            namespace="documents",
            filter={"user_id": state["user_id"]},
        )

        docs = [
            match.get("metadata", {}).get("text")
            for match in result.get("matches", [])
            if match.get("metadata", {}).get("text")
        ]

        # logging.debug(
        #     f"Retrieved {len(docs)}/{INITIAL_TOP_K} docs before rerank "
        #     f"| alpha={alpha} | query='{query[:80]}'"
        # )

        # if docs:
        #     docs = rerank(query=query, docs=docs, top_k=RERANK_TOP_K)
        #     logging.debug(f"Reranked to top {len(docs)} docs")

        return {
            "docs": docs,
            "iterations": iterations + 1,  
        }

    except Exception as e:
        logging.exception(f"Retrieval query failed: {e}")
        return {
            "docs": [],
            "iterations": iterations,   
            "retrieval_error": str(e),
        }