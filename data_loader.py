# data_loader.py
import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredPDFLoader

def load_documents():
    docs = []
    folder = "data/job_guides"

    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if file.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
        elif file.endswith(".pdf"):
            loader = PyPDFLoader(path)
        else:
            continue
        docs.extend(loader.load())
    return docs

if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} document chunks")