from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
import torch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os



load_dotenv()


def load_docs(doc):
    loader = DirectoryLoader(doc, glob="**/*.pdf", loader_cls=PyPDFLoader)
    data = loader.load()
    if len(data) == 0:
        print(f"No documents found in {doc}")
    print(f"Loaded {len(data)} documents from {doc}")
    return data 


def split_docs(docs, chunk_size=1000, chunk_overlap=200):
    text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def create_vector_store(chunks, persist_directory="vector_store"):
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cuda" if torch.cuda.is_available() else "cpu"
        },
         encode_kwargs={
        "normalize_embeddings": True
    }
        
    )

    print("Creating vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"})
    print(f"Vector store created with {vector_store._collection.count()} vectors")
    return vector_store


def main():
    documents = load_docs("docs")
    chunks = split_docs(documents)
    vector_store = create_vector_store(chunks)
    

main()