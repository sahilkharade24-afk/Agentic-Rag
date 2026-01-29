import streamlit as st
import chromadb
from tools.embedder import embed
from config import CHROMA_DB_PATH, COLLECTION_NAME
import hashlib

@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_DB_PATH)

@st.cache_resource
def get_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(COLLECTION_NAME)

def add_docs(docs, metadata=None):
    """Add documents with optional metadata"""
    collection = get_collection()
    embeddings = embed(docs)
    
    # Generate unique IDs based on content hash
    ids = []
    for i, doc in enumerate(docs):
        doc_hash = hashlib.md5(doc.encode()).hexdigest()[:8]
        ids.append(f"doc_{doc_hash}_{i}")
    
    # Add metadata if provided
    if metadata:
        collection.add(
            documents=docs, 
            embeddings=embeddings.tolist(), 
            ids=ids,
            metadatas=metadata
        )
    else:
        collection.add(
            documents=docs, 
            embeddings=embeddings.tolist(), 
            ids=ids
        )

def search(query, k=10):
    """Search with increased retrieval count"""
    collection = get_collection()
    q_emb = embed([query])[0]
    results = collection.query(
        query_embeddings=[q_emb.tolist()], 
        n_results=min(k, collection.count())
    )
    return results["documents"][0] if results["documents"] else []

def clear_collection():
    """Clear all documents from the collection"""
    client = get_chroma_client()
    client.delete_collection(COLLECTION_NAME)
    # The collection will be recreated on next access via get_collection()
    st.cache_resource.clear()
