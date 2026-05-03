from app.state.agent_state import AgentState
from app.llm.llm import model
from app.prompts.all_templates import query_rewriter_prompt
from pydantic import BaseModel, Field
from typing import List
from langchain_core.output_parsers import StrOutputParser
import logging


def query_rewriter(state: AgentState):
    
    try:
        user_query = state.get('query') or state['messages'][-1].content
        
        history = "\n".join([f'{m.type}: {m.content}' for m in state['messages'][:-1]]) if len(state['messages']) > 1 else "None"

        chain = query_rewriter_prompt | model | StrOutputParser()
        response = chain.invoke({'query': user_query, 'history': history})
        return {'refined_query': response}

    except Exception as e:
        logging.error(f"Error in query_rewriter: {e}")
        return {'refined_query': user_query}
