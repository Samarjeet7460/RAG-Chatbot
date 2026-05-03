from app.state.agent_state import AgentState
from app.prompts.all_templates import check_sufficient_prompt
from app.llm.llm import model
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
import logging


class SufficientResponse(BaseModel):
    sufficient: bool
    new_query: str = Field(default="")


#---------------Check if the context if sufficient to generate answer---------------------
def check_sufficient(state: AgentState):
    try:
        if state['docs']:
            history = "\n".join([f'{m.type}: {m.content}' for m in state['messages'][:-1]]) if len(state['messages']) > 1 else "None"
            chain = check_sufficient_prompt | model.with_structured_output(SufficientResponse)
            response: SufficientResponse = chain.invoke({
                'history': history,
                'question': state['refined_query'] or state['messages'][-1].content,
                'context': "\n".join(state["docs"])
            })

            return {
                'is_sufficient': response.sufficient,
                'needs_retrieval': not response.sufficient,
                'new_query': response.new_query,
                'iterations': state['iterations'] + 1 
            }
        else:
            return {
                'is_sufficient': True,
                'needs_retrieval': False,
                'query': '',
                'iterations': state['iterations'] 
            }
    except Exception as e:
        logging.error(f"Error in check_sufficient node: {e}")
        return {
            'is_sufficient': True,
            'needs_retrieval': False,
            'query': '',
            'iterations': state['iterations']
        }