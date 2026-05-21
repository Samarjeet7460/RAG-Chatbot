from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from app.nodes.ingest_node import ingest_documents
from app.nodes.retrieval_node import retrieve
from app.nodes.check_sufficient_node import check_sufficient
from app.nodes.answer_node import answer
from app.state.agent_state import AgentState
from langchain_core.messages import HumanMessage
import uuid
from typing import Optional
from langgraph.prebuilt import ToolNode, tools_condition
from app.tools.all_tools_register import tools


#---------------Build graph for RAG Agent---------------------
class AgentGraph:
    def __init__(self):
        self.ingest_documents = ingest_documents
        self.retrieve = retrieve
        self.check_sufficient = check_sufficient
        self.answer = answer
        self.tool_node = None
        self.workflow = None
        self.checkpoint = InMemorySaver()
        
    def should_continue(self, state: AgentState):
        if state['iterations'] >= state['max_iterations']:
            return 'answer'
        
        if state.get('is_sufficient'):
            return 'answer'
        
        if state.get('needs_retrieval'):
            return 'retrieve'
        
        return 'check_sufficient'
    
    def route_after_decide(self, state: AgentState) -> str:
        return 'retrieve' if state['needs_retrieval'] else 'answer'
    
    def build_graph(self):
        
        self.tool_node = ToolNode(tools)

        graph = StateGraph(AgentState)
        graph.add_node('retrieve', self.retrieve)
        graph.add_node('check_sufficient', self.check_sufficient)
        graph.add_node('answer', self.answer)

        graph.add_edge(START, 'retrieve')
        graph.add_edge('retrieve', 'check_sufficient')
        graph.add_conditional_edges(
            'check_sufficient',
            self.should_continue,
            {
                'retrieve': 'retrieve',
                'check_sufficient': 'check_sufficient',
                'answer': 'answer'
            }
        )
        graph.add_edge('answer', END)
        self.workflow = graph.compile(checkpointer=self.checkpoint)

    def output_result(self, save_path:str, question: str, user_id: str, thread_id: Optional[str]):
        if not self.workflow:
            self.build_graph()

        initial_state: AgentState = {
            "messages": [HumanMessage(content=question)],
            "user_id": user_id,
            "query": question,
            "new_query": "",
            "path": save_path,
            "docs": [],
            "needs_retrieval": False,
            "is_sufficient": False,
            "iterations": 0,
            "max_iterations": 2,
            "final_answer": "",
        }

        result = self.workflow.invoke(
            initial_state, 
            config={"configurable": {
                "thread_id": thread_id or str(uuid.uuid4())
            }}
        )
        return result

