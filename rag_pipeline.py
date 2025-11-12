# rag_pipeline.py
import os
from data_loader import load_documents
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

def build_vectorstore():
    print("Loading documents...")
    docs = load_documents()

    print("Splitting text...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    print("Creating embeddings...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs("vectorstore/faiss_index", exist_ok=True)
    vectorstore.save_local("vectorstore/faiss_index")
    print("FAISS index saved to vectorstore/faiss_index")

if __name__ == "__main__":
    build_vectorstore()