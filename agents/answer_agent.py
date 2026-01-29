import google.generativeai as genai
from config import GOOGLE_API_KEY

genai.configure(api_key=GOOGLE_API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

def generate_answer(query, docs):
    context = "\n".join([f"- {doc}" for doc in docs])
    prompt = f"""
    You are a helpful assistant. Answer the user's question based ONLY on the provided context.
    If the answer is not in the context, say "I don't have enough information to answer this question."

    Context:
    {context}

    Question: {query}
    
    Answer:
    """

    response = model.generate_content(prompt)
    return response.text
