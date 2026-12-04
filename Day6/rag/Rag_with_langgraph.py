from langchain_groq import ChatGroq
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel,Field
from typing import TypedDict,Annotated
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter   
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss

Embeddings = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    groq_api_key=api_key
)

pdf_path = Path(__file__).resolve().parent / "Ai_Engineering.pdf"

loader = PyPDFLoader(str(pdf_path))
docs=loader.load()


splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

vector_store = faiss.from_documents(chunks,Embeddings)

vector_store

retriever = vector_store.as_retriever(search_type='similarity',search_kwargs={'k':4})