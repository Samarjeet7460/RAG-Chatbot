from app.state.agent_state import AgentState
from app.prompts.all_templates import with_context_answer_prompt, general_chat_prompt
from app.llm.llm import model
import logging


def _build_history(messages: list) -> str:
    if len(messages) <= 1:
        return "None"
    return "\n".join(f"{m.type.upper()}: {m.content}" for m in messages[:-1])


def _answer_from_context(question: str, context: str, history: str):
    """RAG path — answer is grounded strictly in retrieved documents."""
    chain = with_context_answer_prompt | model
    return chain.invoke({
        "history": history,
        "question": question,
        "context": context,
    })


def _answer_from_chat(question: str, history: str):
    chain = general_chat_prompt | model
    return chain.invoke({
        "history": history,
        "question": question,
    })


# ─────────────────────────────────────────────
# Answer Node
# ─────────────────────────────────────────────
def answer(state: AgentState) -> dict:

    try:
        docs     = state.get("docs") or []
        messages = state.get("messages") or []
        query    = state.get("query")

        if not messages:
            raise ValueError("State contains no messages.")

        question = query
        if not question:
            raise ValueError("No query found in state.")

        history = _build_history(messages)


        if docs:
            context  = "\n\n---\n\n".join(doc.strip() for doc in docs if doc.strip())
            response = _answer_from_context(question, context, history)
            mode     = "rag"
            logging.info("answer node: RAG mode — %d doc(s) used.", len(docs))

        else:
            response = _answer_from_chat(question, history)
            mode     = "chat"
            logging.info("answer node: Chat mode — no retrieved docs.")

        return {
            "final_answer": response.content,
            "answer_mode":  mode,
            "messages":     [response],
        }

    except Exception as e:
        logging.error("Error in answer node: %s", e, exc_info=True)
        return {
            "final_answer": "An error occurred while generating the answer. Please try again later.",
            "answer_mode":  "error",
            "messages":     [],
        }