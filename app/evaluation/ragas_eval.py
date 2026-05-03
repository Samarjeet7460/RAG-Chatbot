from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from datasets import Dataset
from ragas import evaluate
from app.embeddings_model.sentence_transformer import embedding
from app.llm.llm import model
from app.state.agent_state import AgentState
import logging

try:
    eval_llm = LangchainLLMWrapper(model)
    eval_embedding = LangchainEmbeddingsWrapper(embedding)
except Exception as e:
    raise RuntimeError(f"Failed to load evaluation models: {e}")

def evaluate_rag(state: AgentState) -> dict:
    try:
        if not state.get('docs'):
            scores = {"faithfulness": 1.0, "answer_relevancy": 1.0}
            logging.info(f"No docs to evaluate. Default scores: {scores}")
            return {"eval_scores": scores}
        
        dataset = Dataset.from_dict({
            "question": [state.get('query', '')],
            "answer": [state.get('final_answer', '')],
            "contexts": [state.get('docs', [])],
        })
        
        scores = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy],
            llm=eval_llm,
            embeddings=eval_embedding
        )
        
        logging.info(f"RAGAS Evaluation Scores: faithfulness={scores.get('faithfulness')}, answer_relevancy={scores.get('answer_relevancy')}")

        return {
            "eval_scores": {
                "faithfulness": scores.get("faithfulness", 0.0),
                "answer_relevancy": scores.get("answer_relevancy", 0.0),
            }
        }
    except Exception as e:
        logging.error(f"Error in evaluate_rag: {e}")
        return {
            "eval_scores": {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
            }
        }