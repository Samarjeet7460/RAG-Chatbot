from app.state.agent_state import AgentState
from app.prompts.all_templates import with_context_answer_prompt
from app.prompts.all_templates import without_context_answer_prompt
from app.llm.llm import model
import logging


#---------------Generate answer based on the provided context---------------------
def answer(state: AgentState):
    try:
        if state['docs']:
            context = "\n".join(state["docs"])
        else:
            context = ""

        history = "\n".join([f'{m.type}: {m.content}' for m in state['messages'][:-1]]) if len(state['messages']) > 1 else "None"
        
        if state['docs']:
            chain = with_context_answer_prompt | model
            response = chain.invoke({
                'history': history,
                'question': state['refined_query'] or state['messages'][-1].content, 
                'context': context
            })
        else:
            chain = without_context_answer_prompt | model
            response = chain.invoke({
                'history': history,
                'question': state['refined_query'] or state['messages'][-1].content
            })

        return {
            'final_answer': response.content,
            'messages': [response]
        }
    except Exception as e:
        logging.error(f"Error in answer node: {e}")
        return {
            'final_answer': '',
            'messages': ['']
        }