import os
import sys
from tools.pdf_loader import load_pdf
from tools.vector_store import add_docs, collection
from agents.planner_agent import plan
from agents.retriever_agent import retrieve
from agents.reranker_agent import rerank
from agents.answer_agent import generate_answer

def ingest_data(pdf_path):
    if collection.count() == 0:
        print(f"Loading {pdf_path}...", flush=True)
        if os.path.exists(pdf_path):
            text = load_pdf(pdf_path)
            # Simple chunking for now
            chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
            add_docs(chunks)
            print("Data ingested successfully.", flush=True)
        else:
            print(f"Warning: {pdf_path} not found.", flush=True)
    else:
        print("Data already exists in vector store. Skipping ingestion.", flush=True)

def agentic_rag(query):
    steps = plan(query)
    docs = []

    print(f"Plan for query '{query}': {steps}", flush=True)

    for step in steps:
        if step == "retrieve":
            print("Retrieving documents...", flush=True)
            docs = retrieve(query)
            print(f"Retrieved {len(docs)} documents", flush=True)
        elif step == "rerank":
            print("Reranking documents...", flush=True)
            docs = rerank(query, docs)
            print(f"Reranked to {len(docs)} documents", flush=True)
        elif step == "answer":
            print("Generating answer...", flush=True)
            answer = generate_answer(query, docs)
            return answer
    
    return "No answer generated"

if __name__ == "__main__":
    try:
        # Ensure DATA directory exists or use a valid path
        pdf_file = "DATA/Master the Markets - Complete Summary Guide.pdf" 
        ingest_data(pdf_file)
        
        query = "What is the main concept of this document?"
        answer = agentic_rag(query)
        print("\n" + "="*50, flush=True)
        print("ANSWER:", flush=True)
        print("="*50, flush=True)
        print(answer, flush=True)
        print("="*50, flush=True)
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
