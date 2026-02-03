"""System/user templates for RAG."""

from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Use only the following context to answer the question. "
        "If the answer is not in the context, say so. Do not make up information. "
        "Base your answer strictly on the provided context."
    )),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

RAG_PROMPT_V1 = RAG_PROMPT  # Version for eval comparison
