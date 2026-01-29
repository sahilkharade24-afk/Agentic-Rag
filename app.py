import streamlit as st
import os
from tools.pdf_loader import load_pdf
from tools.vector_store import add_docs, get_collection, clear_collection
from tools.chunker import chunk_text
from agents.planner_agent import plan
from agents.retriever_agent import retrieve
from agents.reranker_agent import rerank
from agents.answer_agent import generate_answer

# Page config
st.set_page_config(
    page_title="Agentic RAG System",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for a premium look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&family=Inter:wght@300;400;500&display=swap');

    :root {
        --primary: #6366f1;
        --secondary: #a855f7;
        --accent: #f43f5e;
        --bg-glass: rgba(255, 255, 255, 0.08);
        --border-glass: rgba(255, 255, 255, 0.2);
        --text-main: #ffffff;
        --text-sub: #e2e8f0;
    }

    .stApp {
        background: radial-gradient(circle at top left, #1e1b4b 0%, #0f172a 50%, #020617 100%);
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
    }

    /* Animated background elements */
    .bg-blob {
        position: fixed;
        width: 600px;
        height: 600px;
        filter: blur(80px);
        z-index: -1;
        opacity: 0.12;
        animation: rotate 20s infinite linear;
    }
    
    .blob-1 { top: -100px; left: -100px; background: var(--primary); }
    .blob-2 { bottom: -100px; right: -100px; background: var(--secondary); }
    
    @keyframes rotate {
        from { transform: rotate(0deg) scale(1); }
        to { transform: rotate(360deg) scale(1.2); }
    }

    /* Glass Panels */
    .glass-card {
        background: var(--bg-glass);
        backdrop-filter: blur(20px);
        border: 1px solid var(--border-glass);
        border-radius: 24px;
        padding: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }

    h1, h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
        color: #ffffff !important;
        text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    }

    /* Chat Styling */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        margin: 1rem 0 !important;
        padding: 1.25rem !important;
        transition: transform 0.2s ease;
    }

    .stChatMessage:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.08) !important;
    }

    /* Sidebar Readability */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.9) !important;
        backdrop-filter: blur(15px);
        border-right: 1px solid var(--border-glass);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] .st-emotion-cache-16idsys p {
        color: #ffffff !important;
        font-weight: 500 !important;
    }

    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        background: none !important;
        -webkit-text-fill-color: initial !important;
    }

    /* Streamlit Widget Labels */
    .stMetric label, .stMetric [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    .stFileUploader label p {
        color: #ffffff !important;
        font-weight: 600 !important;
    }

    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, var(--primary), var(--secondary)) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 1rem !important;
        font-weight: 700 !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 0.85rem !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.5);
        filter: brightness(1.2);
    }

    /* Input Box */
    .stChatInputContainer {
        bottom: 20px !important;
        background: rgba(30, 41, 59, 0.8) !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid var(--border-glass) !important;
        border-radius: 20px !important;
    }

    .stChatInput textarea {
        color: #000000 !important;
    }

    /* Hide Streamlit Header/Footer */
    header { visibility: hidden; }
    footer { visibility: hidden; }

    .doc-badge {
        background: rgba(99, 102, 241, 0.2);
        border: 1px solid var(--primary);
        color: #ffffff;
        padding: 4px 12px;
        border-radius: 100px;
        font-size: 0.75rem;
        font-weight: 700;
    }
</style>

<div class="bg-blob blob-1"></div>
<div class="bg-blob blob-2"></div>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'docs_loaded' not in st.session_state:
    st.session_state.docs_loaded = get_collection().count() > 0

# Header
st.title("🤖 Agentic RAG System")
st.markdown("### Powered by Google Gemini 2.5 Flash")

# Sidebar
with st.sidebar:
    st.header("📚 Document Management")
    
    # Show document count
    doc_count = get_collection().count()
    st.metric("Chunks in Vector Store", doc_count)
    
    # File upload
    st.subheader("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=['pdf'])
    
    if uploaded_file is not None:
        if st.button("Process PDF"):
            with st.spinner("Processing PDF..."):
                try:
                    # Save uploaded file
                    pdf_path = os.path.join("DATA", uploaded_file.name)
                    os.makedirs("DATA", exist_ok=True)
                    with open(pdf_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Load and chunk with better strategy
                    text = st.cache_data(load_pdf)(pdf_path)
                    chunks = st.cache_data(chunk_text)(text, chunk_size=500, overlap=100)
                    
                    # Add metadata
                    metadata = [{"source": uploaded_file.name} for _ in chunks]
                    add_docs(chunks, metadata=metadata)
                    
                    st.success(f"✅ Processed {len(chunks)} chunks from {uploaded_file.name}")
                    st.session_state.docs_loaded = True
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error processing PDF: {str(e)}")
    
    st.divider()
    
    # Clear collection
    if st.button("🗑️ Clear All Documents"):
        if st.session_state.get('confirm_clear', False):
            clear_collection()
            st.session_state.docs_loaded = False
            st.session_state.confirm_clear = False
            st.success("✅ All documents cleared!")
            st.rerun()
        else:
            st.session_state.confirm_clear = True
            st.warning("⚠️ Click again to confirm deletion")
    
    # Clear chat
    if st.button("💬 Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# Main chat interface
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show retrieved docs if available
        if "docs" in message and message["docs"]:
            with st.expander(f"📚 Context Chunks ({len(message['docs'])})"):
                for i, doc in enumerate(message["docs"], 1):
                    st.markdown(f"""
                    <div style="background: rgba(255,255,255,0.03); border-left: 2px solid var(--primary); padding: 12px; margin-bottom: 8px; border-radius: 8px;">
                        <span class="doc-badge">Chunk {i}</span>
                        <p style="margin-top: 8px; font-size: 0.9rem; color: var(--text-sub);">{doc[:400]}...</p>
                    </div>
                    """, unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    if not st.session_state.docs_loaded:
        st.warning("⚠️ Please upload and process a PDF first!")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    # Run agentic RAG
                    steps = plan(prompt)
                    docs = []
                    
                    # Show plan
                    st.caption(f"📋 Plan: {' → '.join(steps)}")
                    
                    for step in steps:
                        if step == "retrieve":
                            docs = retrieve(prompt)
                            st.caption(f"✓ Retrieved {len(docs)} documents")
                        elif step == "rerank":
                            docs = rerank(prompt, docs)
                            st.caption(f"✓ Reranked to {len(docs)} documents")
                        elif step == "answer":
                            answer = generate_answer(prompt, docs)
                            
                            # Display answer
                            st.markdown(f"{answer}")
                            
                            # Add to messages
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "docs": docs
                            })
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"Sorry, I encountered an error: {str(e)}"
                    })

st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: var(--text-sub);'>"
    "Built with ❤️ using Streamlit & Google Gemini"
    "</div>",
    unsafe_allow_html=True
)
