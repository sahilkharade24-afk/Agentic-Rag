import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CHROMA_DB_PATH = os.path.join(os.getcwd(), "chroma_db")
COLLECTION_NAME = "agentic_rag"

if not OPENAI_API_KEY and not GOOGLE_API_KEY:
    print("Warning: Neither OPENAI_API_KEY nor GOOGLE_API_KEY found in .env file.")
elif not GOOGLE_API_KEY:
    print("Warning: GOOGLE_API_KEY not found in .env file.")
