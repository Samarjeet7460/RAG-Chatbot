from app.state.agent_state import AgentState
from app.embeddings_model.sentence_transformer import embedding, bm25
from app.vector_store.pinecone import index
import logging

# ── Constants ────────────────────────────────────────────────────────────────
EMBEDDING_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEFAULT_ALPHA = 0.5
INITIAL_TOP_K = 15
MIN_SCORE_THRESHOLD = 0.30


# ── Helpers ──────────────────────────────────────────────────────────────────

def _validate_alpha(alpha: float) -> None:
    if not isinstance(alpha, (int, float)) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be a float in [0.0, 1.0], got {alpha!r}")


def _encode_sparse(query: str) -> dict:
    raw_sparse = bm25.encode_queries([query])[0]
    if "indices" not in raw_sparse or "values" not in raw_sparse:
        raise ValueError(f"Unexpected BM25 output format: {raw_sparse}")
    return raw_sparse


def _extract_query_string(state: AgentState) -> str:
    query = state.get("new_query") or state.get("query")
    if query:
        return str(query).strip()

    messages = state.get("messages", [])
    if not messages:
        raise ValueError("No query found in state: 'new_query', 'query', and 'messages' are all empty.")

    last_message = messages[-1]

    if hasattr(last_message, "content"):
        return str(last_message.content).strip()

    if isinstance(last_message, dict):
        return str(last_message.get("content", "")).strip()

    return str(last_message).strip()


def _filter_by_score(matches: list, min_score: float) -> list:
    return [m for m in matches if m.get("score", 0.0) >= min_score]


def _deduplicate(docs: list[str]) -> list[str]:
    seen = set()
    result = []
    for doc in docs:
        if doc not in seen:
            seen.add(doc)
            result.append(doc)
    return result


# ── Retrieve Node ─────────────────────────────────────────────────────────────

def retrieve(state: AgentState) -> dict:
    iterations = state.get("iterations", 0)

    # ── 1. Validate inputs ────────────────────────────────────────────────────
    try:
        query = _extract_query_string(state)
        if not query:
            raise ValueError("Extracted query is empty.")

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
        dense_input = EMBEDDING_INSTRUCTION + query if EMBEDDING_INSTRUCTION else query
        dense_query = embedding.embed_query(dense_input)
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

        matches = result.get("matches", [])

        # ── 4. Filter by score ────────────────────────────────────────────────
        filtered_matches = _filter_by_score(matches, min_score=MIN_SCORE_THRESHOLD)

        if not filtered_matches:
            logging.warning(
                f"No matches passed the score threshold ({MIN_SCORE_THRESHOLD}). "
                f"Raw match scores: {[round(m.get('score', 0), 4) for m in matches]}"
            )

        # ── 5. Extract + deduplicate text ─────────────────────────────────────
        raw_docs = [
            match.get("metadata", {}).get("text")
            for match in filtered_matches
            if match.get("metadata", {}).get("text")
        ]
        docs = _deduplicate(raw_docs)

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