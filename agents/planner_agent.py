def plan(query):
    if "compare" in query or "difference" in query:
        return ["retrieve", "rerank", "answer"]
    elif "explain" in query or "what is" in query:
        return ["retrieve", "answer"]
    else:
        return ["retrieve", "rerank", "answer"]
