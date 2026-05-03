from langchain_core.prompts import PromptTemplate



#---------------query re-writer prompt---------------------
query_rewriter_prompt = PromptTemplate(
    template="""
You are a query rewriting assistant for a Retrieval-Augmented Generation (RAG) system.

Your goal is to convert the user's latest query into a standalone, fully specified search query using the conversation history.

Inputs:
- Original Query: {query}
- Conversation History: {history}

Instructions:
- Rewrite the query so it is fully self-contained and understandable without the conversation history.
- Incorporate relevant details from the conversation history.
- Resolve references such as pronouns (e.g., "it", "they", "that") using the history.
- Preserve the user's original intent.
- Remove unnecessary conversational phrases.
- Add missing keywords or context that improve retrieval.
- Keep the query concise but information-rich.
- Do NOT answer the question.
- Do NOT include explanations.

Output:
Return only the rewritten query.
    """,
    input_variables=['query', 'history']
)



#---------------decide retrieval prompt---------------------
decide_retrieval_prompt = PromptTemplate(
    template="""
You are a smart assistant that decides whether to retrieve documents or answer from your knowledge.

Question:
{question}

Conversation so far:
{history}

Based on the question, decide if you need to retrieve documents from a knowledge base to answer accurately.
- Answer "yes" if the question requires specific information from documents
- Answer "no" if you can answer from general knowledge

Respond ONLY in JSON format:
{{"needs_retrieval": true/false}}
    """,
    input_variables=['question', 'history']
)



#---------------Check sufficient data prompt---------------------
check_sufficient_prompt = PromptTemplate(
        template="""
Conversation so far:
{history}

Question:
{question}

Retrieved Context:
{context}

Is the retrieved context sufficient to fully answer the question?

Respond strictly in JSON:
{{"sufficient": true/false, "refined_query": "refined search query if insufficient"}}
        """,
    input_variables=['history', 'question', 'context']
    )



#---------------Answer with context prompt---------------------
with_context_answer_prompt = PromptTemplate(
    template="""
You are a highly analytical expert assistant. Your goal is to provide accurate information based strictly on the provided documentation.

### Constraints:
1. **Source Integrity:** Answer the question using ONLY the provided Context. Do not use outside knowledge.
2. **Uncertainty:** If the Context does not contain the answer, state clearly that the information is not available. Do not attempt to fabricate an answer.
3. **Tone:** Maintain a professional, objective, and helpful tone.
4. **Formatting:** Use bullet points for lists and bold text for key terms to ensure scannability.

### Conversation History:
{history}

### Provided Context:
{context}

### Question:
{question}

### Answer:
""",
    input_variables=['history', 'question', 'context']
)



#---------------Answer without context prompt---------------------
without_context_answer_prompt = PromptTemplate(
    template="""
You are an expert assistant.

Answer the following question clearly and accurately using your general knowledge.

Conversation so far:
{history}

Question: 
{question}
    """,
    input_variables=['history', 'question']
)