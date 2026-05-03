from app.state.agent_state import AgentState
from app.prompts.all_templates import decide_retrieval_prompt
from app.llm.llm import model
from pydantic import BaseModel
import logging

#---------------Decide if retrieval is needed for generate answer---------------------

class DecideRetrieve(BaseModel):
    needs_retrieval: bool

def decide_retrieval(state: AgentState):
    try:
        history = "\n".join([f'{m.type}: {m.content}' for m in state['messages'][:-1]]) if len(state['messages']) > 1 else "None"
        chain = decide_retrieval_prompt | model.with_structured_output(DecideRetrieve)

        response: DecideRetrieve = chain.invoke({
            'question': state['refined_query'] or state['messages'][-1].content,
            'history': history
        })

        return {
            'needs_retrieval': response.needs_retrieval,
        }
    
    except Exception as e:
        logging.error(f"decide_retrieval failed: {e}")
        return {
            'needs_retrieval': True,
        }