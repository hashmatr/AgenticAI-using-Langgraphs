
from langchain_groq import ChatGroq

from langgraph.graph import START, END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import (
    BaseMessage,
    HumanMessage
)

from langchain_core.tools import tool

from typing import TypedDict, Annotated

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langgraph.graph.message import add_messages

from dotenv import load_dotenv
from pathlib import Path

import os


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")


# --------------------------------------------------
# 2. Initialize Groq LLM
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    groq_api_key=api_key
)


# --------------------------------------------------
# 3. Load PDF
# --------------------------------------------------

pdf_path = Path(__file__).resolve().parent / "Ai_Engineering.pdf"

loader = PyPDFLoader(str(pdf_path))

docs = loader.load()


# --------------------------------------------------
# 4. Split documents
# --------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(docs)


# --------------------------------------------------
# 5. Initialize HuggingFace embeddings
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)


# --------------------------------------------------
# 6. Create FAISS vector store
# --------------------------------------------------

vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)


# --------------------------------------------------
# 7. Define RAG tool
# --------------------------------------------------

@tool
def rag(query: str):
    """
    Retrieve the most relevant information from
    the AI Engineering PDF document.
    """

    result = retriever.invoke(query)

    context = [
        doc.page_content for doc in result
    ]

    metadata = [
        doc.metadata for doc in result
    ]

    return {
        "query": query,
        "context": context,
        "metadata": metadata
    }


tools = [rag]


# --------------------------------------------------
# 8. Bind tools to LLM
# --------------------------------------------------

llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------------
# 9. Define LangGraph state
# --------------------------------------------------

class RAGState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# --------------------------------------------------
# 10. Define chat node
# --------------------------------------------------

def chat_node(state: RAGState):

    messages = state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


# --------------------------------------------------
# 11. Create tool node
# --------------------------------------------------

tools_node = ToolNode(tools)


# --------------------------------------------------
# 12. Build LangGraph workflow
# --------------------------------------------------

workflow = StateGraph(RAGState)

workflow.add_node("chat_node", chat_node)

workflow.add_node("tools", tools_node)


# Define edges

workflow.add_edge(START, "chat_node")

workflow.add_conditional_edges(
    "chat_node",
    tools_condition
)

workflow.add_edge("tools", "chat_node")

workflow.add_edge("chat_node", END)


# Compile graph

chatbot = workflow.compile()


# --------------------------------------------------
# 13. Invoke chatbot
# --------------------------------------------------

result = chatbot.invoke({
    "messages": [
        HumanMessage(
            content="Using the AI engineering book, tell me the definition of foundation models."
        )
    ]
})


# --------------------------------------------------
# 14. Print final response
# --------------------------------------------------

print("\n========== AI RESPONSE ==========\n")

print(result["messages"][-1].content)
