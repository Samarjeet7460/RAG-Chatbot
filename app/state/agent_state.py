from typing import TypedDict, List, Annotated, Any, Dict
from langgraph.graph.message import BaseMessage, add_messages


#---------------Defining Agent state---------------------
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_id: str
    query: str
    refined_query: str
    new_query: str
    path: str
    docs: List[Any]
    needs_retrieval: bool
    is_sufficient: bool
    iterations: int 
    max_iterations: int = 5
    final_answer: str
    alpha: int = 0.5
    eval_scores: Dict[str, float]
