"""
app.py — Streamlit Chat Interface
====================================
Polished chat UI with two modes: General Chat and PDF Q&A.
Run with: streamlit run app.py
"""

import streamlit as st
import uuid

from chatbot import chat_stream
from rag import load_and_split_pdf_from_bytes, create_vector_store, query_pdf_stream
from memory import clear_session, get_message_count
import config


# ── Page Configuration ──────────────────────────────────────
st.set_page_config(
    page_title="🤖 LangChain Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for Premium Look ─────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #888;
        font-size: 0.95rem;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li,
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #e0e0e0;
    }

    /* Mode badge */
    .mode-badge {
        display: inline-block;
        padding: 0.35rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .mode-chat {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
    }
    .mode-pdf {
        background: linear-gradient(135deg, #f093fb, #f5576c);
        color: white;
    }

    /* Status cards */
    .status-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    /* Chat messages animation */
    .stChatMessage {
        animation: fadeIn 0.3s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #666;
        font-size: 0.8rem;
        padding-top: 2rem;
        border-top: 1px solid rgba(255,255,255,0.1);
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialization ─────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_mode" not in st.session_state:
    st.session_state.chat_mode = "💬 General Chat"

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = 0


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # Mode selector
    mode = st.radio(
        "Chat Mode",
        ["💬 General Chat", "📄 PDF Q&A"],
        index=0 if st.session_state.chat_mode == "💬 General Chat" else 1,
        help="Switch between general conversation and PDF document Q&A.",
    )
    st.session_state.chat_mode = mode

    st.markdown("---")

    # PDF uploader (shown only in PDF mode)
    if mode == "📄 PDF Q&A":
        st.markdown("### 📎 Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help=f"Max size: {config.MAX_UPLOAD_SIZE_MB} MB",
        )

        if uploaded_file is not None:
            # Only process if it's a new file
            if uploaded_file.name != st.session_state.pdf_name:
                with st.spinner("📖 Processing PDF..."):
                    try:
                        file_bytes = uploaded_file.read()
                        chunks = load_and_split_pdf_from_bytes(
                            file_bytes, uploaded_file.name
                        )
                        vector_store = create_vector_store(chunks)
                        st.session_state.retriever = vector_store.as_retriever(
                            search_kwargs={"k": config.MAX_RETRIEVAL_RESULTS}
                        )
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.pdf_chunks = len(chunks)
                        st.success(f"✅ Loaded **{uploaded_file.name}**")
                    except Exception as e:
                        st.error(f"❌ Failed to process PDF: {e}")

        # Show PDF info
        if st.session_state.pdf_name:
            st.markdown(
                f'<div class="status-card">'
                f"📄 **{st.session_state.pdf_name}**<br>"
                f"📦 {st.session_state.pdf_chunks} chunks indexed"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Session info
    st.markdown("### 📊 Session Info")
    msg_count = len(st.session_state.messages)
    st.markdown(f"🆔 Session: `{st.session_state.session_id}`")
    st.markdown(f"💬 Messages: **{msg_count}**")

    st.markdown("---")

    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.rerun()

    # New session button
    if st.button("➕ New Session", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()


# ── Main Chat Area ───────────────────────────────────────────
# Header
mode_class = "mode-chat" if mode == "💬 General Chat" else "mode-pdf"
mode_label = "General Chat" if mode == "💬 General Chat" else "PDF Q&A"

st.markdown(
    f"""
    <div class="main-header">
        <h1>🤖 LangChain Chatbot</h1>
        <p>Powered by Gemini &bull; <span class="mode-badge {mode_class}">{mode_label}</span></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# API key check
if not config.GOOGLE_API_KEY or config.GOOGLE_API_KEY == "your-google-api-key-here":
    st.error(
        "🔑 **Google API key not configured!**\n\n"
        "1. Open `.env` in the project root\n"
        "2. Set `GOOGLE_API_KEY=your-key-here`\n"
        "3. Restart the app with `streamlit run app.py`"
    )
    st.stop()

# PDF mode warning if no doc uploaded
if mode == "📄 PDF Q&A" and st.session_state.retriever is None:
    st.warning("📎 Please upload a PDF document in the sidebar to get started.")

# Display chat history
for message in st.session_state.messages:
    avatar = "👤" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Type your message here..."):
    # Add user message to history and display
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant", avatar="🤖"):
        try:
            if mode == "💬 General Chat":
                # Stream general chat response
                response = st.write_stream(
                    chat_stream(prompt, st.session_state.session_id)
                )
            else:
                # Stream PDF Q&A response
                if st.session_state.retriever is None:
                    response = "📎 Please upload a PDF document first using the sidebar."
                    st.markdown(response)
                else:
                    response = st.write_stream(
                        query_pdf_stream(
                            prompt,
                            st.session_state.retriever,
                            st.session_state.session_id,
                        )
                    )
        except Exception as e:
            response = f"❌ Error: {e}"
            st.error(response)

    # Save assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": response})

# Footer
st.markdown(
    '<div class="footer">'
    "Built with LangChain &bull; Gemini &bull; Streamlit &bull; FAISS"
    "</div>",
    unsafe_allow_html=True,
)
