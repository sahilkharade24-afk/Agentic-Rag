from tools.vector_store import search

def retrieve(query):
    docs = search(query)
    return docs
