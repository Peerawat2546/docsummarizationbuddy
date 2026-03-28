"""PDF Summarization Buddy - Streamlit App"""

import streamlit as st
from llm_providers import get_llm_provider
from rag_engine import SimpleRAG

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Document Summarization Buddy",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }

.stApp { background: #0d0f14; color: #e8e6df; }

[data-testid="stSidebar"] { background: #13151c !important; border-right: 1px solid #1f2230; }
[data-testid="stSidebar"] * { color: #c8c6bf !important; }

.buddy-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #f0ede6;
    margin-bottom: 0;
    line-height: 1;
}
.buddy-sub { font-size: 0.95rem; color: #6b6e7e; margin-top: 4px; font-weight: 300; }
.buddy-accent { color: #7c6af7; }

[data-testid="stFileUploader"] {
    background: #13151c;
    border: 1.5px dashed #2a2d3e;
    border-radius: 12px;
    padding: 8px;
}

.summary-card {
    background: #161824;
    border: 1px solid #2a2d3e;
    border-left: 3px solid #7c6af7;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin: 1rem 0;
}
.summary-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7c6af7;
    margin-bottom: 0.8rem;
}

.chat-wrap { display: flex; flex-direction: column; gap: 12px; margin-bottom: 1rem; }
.msg-user {
    background: #1c1e2e;
    border: 1px solid #2a2d3e;
    border-radius: 12px 12px 4px 12px;
    padding: 0.75rem 1rem;
    align-self: flex-end;
    max-width: 80%;
    font-size: 0.92rem;
    color: #d8d6cf;
}
.msg-assistant {
    background: #13151c;
    border: 1px solid #2a2d3e;
    border-left: 3px solid #7c6af7;
    border-radius: 4px 12px 12px 12px;
    padding: 0.75rem 1rem;
    max-width: 88%;
    font-size: 0.92rem;
    color: #d8d6cf;
    line-height: 1.65;
}
.msg-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 4px;
    color: #5a5d70;
}
.source-chip {
    display: inline-block;
    background: #1a1c2a;
    border: 1px solid #2a2d3e;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.72rem;
    color: #6b6e7e;
    margin: 2px 4px 2px 0;
}
.stat-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #1a1c2a;
    border: 1px solid #2a2d3e;
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.8rem;
    color: #8a8d9e;
    margin-right: 8px;
}
.stat-pill span { color: #c8c6bf; font-weight: 500; }

.stButton > button {
    background: #7c6af7 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    padding: 0.5rem 1.4rem !important;
    transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

.stTextInput > div > div > input {
    background: #13151c !important;
    border: 1px solid #2a2d3e !important;
    border-radius: 8px !important;
    color: #e8e6df !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 2px rgba(124,106,247,0.15) !important;
}

[data-testid="stExpander"] {
    background: #13151c;
    border: 1px solid #1f2230;
    border-radius: 8px;
}
hr { border-color: #1f2230; }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
for key, default in [
    ("rag", None),
    ("rag_key", ""),
    ("summary", None),
    ("chat_history", []),
    ("doc_ready", False),
    ("doc_stats", {}),
    ("last_file_key", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuration")
    st.markdown("---")

    llm_choice = st.radio(
        "LLM Engine",
        ["Gemini (API)", "TinyLlama (Local)"],
        index=0,
    )

    api_key = None
    if "Gemini" in llm_choice:
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIza...",
            help="Get your free key at aistudio.google.com",
        )

    st.markdown("---")
    top_k = st.slider("Chunks retrieved per question", 2, 6, 4)

    # Show active model name after init
    if st.session_state.rag is not None and "Gemini" in llm_choice:
        llm_obj = st.session_state.rag.llm
        if hasattr(llm_obj, "model_name") and llm_obj.model_name:
            st.success("Active model: " + llm_obj.model_name)

    # List available models button
    if "Gemini" in llm_choice and api_key and api_key.strip():
        if st.button("List my available models"):
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key.strip())
                names = []
                for m in genai.list_models():
                    if hasattr(m, "supported_generation_methods"):
                        if "generateContent" in m.supported_generation_methods:
                            names.append(m.name.replace("models/", ""))
                if names:
                    model_list = "\n".join("- " + n for n in sorted(names))
                    st.info("Available models:\n" + model_list)
                else:
                    st.warning("No generateContent models found for this key.")
            except Exception as e:
                st.error("Could not list models: " + str(e))

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.78rem;color:#4a4d60;line-height:1.6'>"
        "Powered by FAISS, SentenceTransformers, PyPDF2"
        "</div>",
        unsafe_allow_html=True,
    )

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    '<p class="buddy-title">PDF <span class="buddy-accent">Buddy</span></p>'
    '<p class="buddy-sub">Upload a document - get an instant summary, then ask anything about it.</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Guard: require API key for Gemini ─────────────────────────────────────────
if "Gemini" in llm_choice and not api_key:
    st.warning("Enter your Gemini API key in the sidebar to get started.")
    st.stop()

# ── Initialise RAG (reinits when key or model choice changes) ──────────────────
rag_cache_key = llm_choice + "::" + (api_key or "").strip()

if st.session_state.rag_key != rag_cache_key or st.session_state.rag is None:
    with st.spinner("Warming up the engine..."):
        try:
            provider_type = "gemini" if "Gemini" in llm_choice else "tinyllama"
            llm = get_llm_provider(provider_type, api_key=(api_key or "").strip())
            rag = SimpleRAG(llm_provider=llm)
            st.session_state.rag = rag
            st.session_state.rag_key = rag_cache_key
            st.session_state.summary = None
            st.session_state.chat_history = []
            st.session_state.doc_ready = False
            st.session_state.doc_stats = {}
        except Exception as e:
            st.error("Failed to initialise LLM: " + str(e))
            st.stop()

rag = st.session_state.rag

# ── Upload section ─────────────────────────────────────────────────────────────
col_upload, col_info = st.columns([2, 1])

with col_upload:
    st.markdown("#### Upload your document")
    uploaded_file = st.file_uploader(
        "Drop a PDF or TXT file here",
        type=["pdf", "txt"],
        label_visibility="collapsed",
    )

with col_info:
    if st.session_state.doc_ready and st.session_state.doc_stats:
        stats = st.session_state.doc_stats
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="stat-pill">chunks: <span>'
            + str(stats.get("chunks", 0))
            + "</span></div>"
            '<div class="stat-pill">words: <span>'
            + str(stats.get("words", 0))
            + "</span></div>",
            unsafe_allow_html=True,
        )

# ── Process document on upload ─────────────────────────────────────────────────
if uploaded_file is not None:
    file_key = uploaded_file.name + "_" + str(uploaded_file.size)

    if st.session_state.last_file_key != file_key:
        st.session_state.summary = None
        st.session_state.chat_history = []
        st.session_state.doc_ready = False
        st.session_state.last_file_key = file_key

        with st.spinner("Reading document..."):
            try:
                if uploaded_file.type == "application/pdf":
                    text = rag.load_pdf(uploaded_file)
                else:
                    text = rag.load_txt(uploaded_file)

                if not text.strip():
                    st.error("Could not extract text from this file. Try a different PDF.")
                    st.stop()

                rag.process_document(text)
                st.session_state.doc_stats = {
                    "chunks": len(rag.chunks),
                    "words": len(text.split()),
                }
                st.session_state.doc_ready = True

            except Exception as e:
                st.error("Error reading file: " + str(e))
                st.stop()

        with st.spinner("Generating summary..."):
            try:
                st.session_state.summary = rag.summarize()
            except Exception as e:
                st.session_state.summary = "Summary failed: " + str(e)

        st.rerun()

# ── Summary display ────────────────────────────────────────────────────────────
if st.session_state.doc_ready and st.session_state.summary:
    st.markdown("---")
    st.markdown(
        '<div class="summary-card">'
        '<div class="summary-label">Document Summary</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(st.session_state.summary)

    with st.expander("Raw text preview (first 800 characters)"):
        st.code(rag.full_text[:800], language=None)

    st.markdown("---")

# ── Q&A Chat section ───────────────────────────────────────────────────────────
if st.session_state.doc_ready:
    st.markdown("#### Ask about the document")

    if st.session_state.chat_history:
        chat_html = '<div class="chat-wrap">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += (
                    '<div style="display:flex;flex-direction:column;align-items:flex-end">'
                    '<div class="msg-label">You</div>'
                    '<div class="msg-user">' + msg["content"] + "</div>"
                    "</div>"
                )
            else:
                chat_html += (
                    '<div style="display:flex;flex-direction:column;align-items:flex-start">'
                    '<div class="msg-label">PDF Buddy</div>'
                    '<div class="msg-assistant">' + msg["content"] + "</div>"
                    "</div>"
                )
        chat_html += "</div>"
        st.markdown(chat_html, unsafe_allow_html=True)

    with st.form("chat_form", clear_on_submit=True):
        col_q, col_btn = st.columns([5, 1])
        with col_q:
            user_question = st.text_input(
                "Question",
                placeholder="e.g. What are the main conclusions?",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button("Ask")

    if submitted and user_question.strip():
        st.session_state.chat_history.append(
            {"role": "user", "content": user_question.strip()}
        )

        with st.spinner("Thinking..."):
            try:
                result = rag.ask(user_question.strip(), chat_history=st.session_state.chat_history, top_k=top_k)
                answer = result["answer"]
                sources = result["sources"]
            except Exception as e:
                answer = "Sorry, something went wrong: " + str(e)
                sources = []

        if sources:
            chips = "".join(
                '<span class="source-chip">chunk ' + str(i + 1) + " | score: " + str(score) + "</span>"
                for i, (_, score) in enumerate(sources)
            )
            answer_html = (
                answer
                + '<div style="margin-top:8px">'
                + '<span style="font-size:0.72rem;color:#5a5d70">Sources: </span>'
                + chips
                + "</div>"
            )
        else:
            answer_html = answer

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer_html}
        )
        st.rerun()

    if st.session_state.chat_history:
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()

elif not uploaded_file:
    st.markdown(
        '<div style="text-align:center;padding:3rem 1rem;color:#3a3d52">'
        '<div style="font-size:3rem;margin-bottom:1rem">📄</div>'
        '<div style="font-family:Syne,sans-serif;font-size:1.1rem;color:#4a4d60">'
        "Upload a PDF or TXT file to get started"
        "</div>"
        '<div style="font-size:0.85rem;margin-top:0.5rem;color:#3a3d52">'
        "Your document will be summarised automatically, then you can ask questions about it."
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
