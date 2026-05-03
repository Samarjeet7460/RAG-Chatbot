from sentence_transformers import CrossEncoder



#-----------------------BGE Re-Ranker for more accuracy------------------------
try:
    print("Loading Re-Ranker Model (BAAI/bge-reranker-base)")
    reranker_model = CrossEncoder("BAAI/bge-reranker-base")

    def rerank(query, docs, top_k=10):
        pairs = [[query, doc] for doc in docs]
        scores = reranker_model.predict(pairs)

        scored_docs = list(zip(docs, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        reranked_docs = [doc for doc, _ in scored_docs[:top_k]]
        return reranked_docs
    print("Re-Ranker Model (BAAI/bge-reranker-base) load successfully!")
    
except Exception as e:
    raise RuntimeError(f"Failed to load Re-Ranker model (BAAI/bge-reranker-base): {e}")

