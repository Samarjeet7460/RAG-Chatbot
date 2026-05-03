from app.state.agent_state import AgentState
from app.prompts.all_templates import with_context_answer_prompt
from app.prompts.all_templates import without_context_answer_prompt
from app.llm.llm import model
import logging


#---------------Generate answer based on the provided context---------------------
def answer(state: AgentState):
    try:
        docs = state.get('docs') or []
        messages = state.get('messages', [])
        refined_query = state.get('refined_query')

        if not messages:
            raise ValueError("No messages found in state")

        question = refined_query or messages[-1].content
        history = (
            "\n".join(f"{m.type}: {m.content}" for m in messages[:-1])
            if len(messages) > 1 else "None"
        )

        if docs:
            context = "\n\n".join(doc.strip() for doc in docs)
            chain = with_context_answer_prompt | model
            response = chain.invoke({
                'history': history,
                'question': question,
                'context': context
            })
        else:
            chain = without_context_answer_prompt | model
            response = chain.invoke({
                'history': history,
                'question': question
            })

        return {
            'final_answer': response.content,
            'messages': [response]
        }

    except Exception as e:
        logging.error(f"Error in answer node: {e}", exc_info=True)
        return {
            'final_answer': '',
            'messages': []   # ← empty list, not a list with a bad string
        }