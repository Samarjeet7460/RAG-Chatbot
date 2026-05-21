from typing import TypedDict, List, Annotated, Any, Dict, Optional
from langgraph.graph.message import BaseMessage, add_messages


#---------------Defining Agent state---------------------
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_id: str
    query: str
    new_query: str
    path: str
    docs: List[Any]
    needs_retrieval: bool
    is_sufficient: bool
    iterations: int 
    max_iterations: int = 2
    final_answer: str
    alpha: float = 0.5
