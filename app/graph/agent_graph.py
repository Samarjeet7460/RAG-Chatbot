from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from app.nodes.ingest_node import ingest_documents
from app.nodes.query_rewriter_node import query_rewriter
from app.nodes.decide_retrieval import decide_retrieval
from app.nodes.retrieval_node import retrieve
from app.nodes.check_sufficient_node import check_sufficient
from app.nodes.answer_node import answer
from app.evaluation.ragas_eval import evaluate_rag
from app.state.agent_state import AgentState
from langchain_core.messages import HumanMessage
import uuid
from typing import Optional


#---------------Build graph for RAG Agent---------------------
class AgentGraph:
    def __init__(self):
        self.ingest_documents = ingest_documents
        self.query_rewriter = query_rewriter
        self.decide_retrieval = decide_retrieval
        self.retrieve = retrieve
        self.check_sufficient = check_sufficient
        self.answer = answer
        self.workflow = None
        self.checkpoint = InMemorySaver()
        
    def should_continue(self, state: AgentState):
        if state['iterations'] >= state['max_iterations']:
            return 'answer'
        
        if state.get('is_sufficient', False):
            return 'answer'
        
        if state.get('needs_retrieval', False):
            return 'retrieve'
        
        return 'check_sufficient'
    
    def route_after_decide(self, state: AgentState) -> str:
        return 'retrieve' if state['needs_retrieval'] else 'answer'
    
    def build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node('decide_retrieval', self.decide_retrieval)
        graph.add_node('query_rewriter', self.query_rewriter)
        graph.add_node('retrieve', self.retrieve)
        graph.add_node('check_sufficient', self.check_sufficient)
        graph.add_node('answer', self.answer)

        graph.add_edge(START, 'query_rewriter')
        graph.add_edge('query_rewriter', 'decide_retrieval')
        graph.add_conditional_edges(
            'decide_retrieval',
            self.route_after_decide,
            {
                'retrieve': 'retrieve',
                'answer': 'answer'
            }
        )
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
            "query": question,
            "refined_query": "",
            "path": save_path,
            "user_id": user_id,
            "new_query": "",
            "docs": [],
            "needs_retrieval": False,
            "is_sufficient": False,
            "iterations": 0,
            "max_iterations": 5,
            "final_answer": "",
        }

        result = self.workflow.invoke(
            initial_state, 
            config={"configurable": {
                "thread_id": thread_id or str(uuid.uuid4())
            }}
        )
        return result

