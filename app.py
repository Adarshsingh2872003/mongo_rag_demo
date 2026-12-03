"""Personal AI Assistant UI styled after ChatGPT / Claude, backed by MongoDB RAG & Groq."""
import os
import tempfile
import uuid

import streamlit as st

import config
import database
import rag

st.set_page_config(
    page_title=f"{config.CANDIDATE_NAME} · AI Assistant",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    /* Global canvas matching Claude / ChatGPT dark mode */
    [data-testid="stAppViewContainer"] {
        background: #131316;
        color: #ececf1;
    }
    [data-testid="stHeader"] {
        background: rgba(19, 19, 22, 0.85);
        backdrop-filter: blur(8px);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 820px;
        padding-top: 2.2rem;
        padding-bottom: 5.5rem;
    }
    [data-testid="stSidebar"] {
        background: #17171b;
        border-right: 1px solid #26262d;
    }

    /* Chat messages: clean borderless editorial flow for assistant, subtle pill for user */
    [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        padding: 0.75rem 0.25rem;
        margin-bottom: 0.25rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #212127;
        border: 1px solid #2c2c34;
        border-radius: 16px;
        padding: 0.85rem 1.1rem;
        margin: 0.5rem 0;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        font-size: 0.98rem;
        line-height: 1.68;
        color: #e6e6eb;
    }

    /* Welcome hero */
    .hero-wrap {
        text-align: center;
        padding: 2.6rem 1rem 1.6rem;
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: #e59578;
        background: rgba(217, 119, 87, 0.12);
        border: 1px solid rgba(217, 119, 87, 0.28);
        border-radius: 999px;
        padding: 0.28rem 0.8rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        color: #f4f4f6;
        margin-bottom: 0.5rem;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #9b9ba7;
        max-width: 560px;
        margin: 0 auto 1.4rem;
        line-height: 1.55;
    }

    /* Prompt suggestion cards */
    div.stButton > button {
        border-radius: 12px;
        border: 1px solid #2b2b33;
        background: #1a1a1f;
        color: #d8d8e0;
        font-size: 0.88rem;
        padding: 0.65rem 0.85rem;
        text-align: left;
        transition: border-color 0.15s ease, background 0.15s ease;
    }
    div.stButton > button:hover {
        border-color: #d97757;
        background: #222229;
        color: #ffffff;
    }

    /* Floating chat input without harsh red border */
    [data-testid="stBottom"] {
        background: linear-gradient(180deg, rgba(19,19,22,0) 0%, #131316 32%);
    }
    [data-testid="stChatInput"] > div {
        background: #1d1d22 !important;
        border: 1px solid #303039 !important;
        border-radius: 18px !important;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35);
    }
    [data-testid="stChatInput"] > div:focus-within {
        border-color: #5c5c6b !important;
        box-shadow: 0 0 0 1px rgba(217, 119, 87, 0.35), 0 8px 28px rgba(0, 0, 0, 0.4) !important;
    }

    /* Subtle sources expander */
    [data-testid="stExpander"] {
        border: 1px solid #25252d !important;
        border-radius: 10px !important;
        background: #17171c !important;
        margin-top: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("View resume sources", expanded=False):
        for i, source in enumerate(sources, 1):
            section = source.get("section")
            section_label = f" · {section}" if section else ""
            st.markdown(
                f"**[{i}]** `{source['source']}`{section_label} "
                f"· chunk #{source['chunk_index']} · score `{float(source.get('score', 0.0)):.3f}`"
            )
            st.caption(source["text"])


problems = config.validate()
if problems:
    st.error("Configuration problems:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()

try:
    database.ping()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not connect to MongoDB: {exc}")
    st.stop()

collection = database.get_collection()
chat_collection = database.get_chat_collection()

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

# Auto-ingest default resume if DB is empty or holds legacy chunks without rich metadata.
if config.AUTO_INGEST_DEFAULT and not st.session_state.get("auto_ingest_attempted") and os.path.exists(config.DEFAULT_DATA_FILE):
    total_docs = database.count_documents(collection)
    has_rich_metadata = collection.count_documents({"metadata": {"$exists": True}}) > 0
    if total_docs == 0 or not has_rich_metadata:
        st.session_state.auto_ingest_attempted = True
        try:
            with st.spinner(f"Preparing {config.CANDIDATE_NAME}'s resume knowledge base..."):
                rag.ingest_file(config.DEFAULT_DATA_FILE, replace_all=(total_docs > 0))
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Automatic resume indexing failed: `{exc}`")

if "messages" not in st.session_state:
    st.session_state.messages = database.load_chat_messages(
        chat_collection,
        session_id=st.session_state.session_id,
    )

# Minimal ChatGPT / Claude style sidebar
with st.sidebar:
    st.markdown(f"### {config.CANDIDATE_NAME}")
    st.caption("Personal AI Resume Assistant")

    if st.button("＋ New chat", use_container_width=True):
        st.session_state.messages = []
        database.clear_chat_history(chat_collection, session_id=st.session_state.session_id)
        st.session_state.session_id = uuid.uuid4().hex
        st.rerun()

    st.divider()
    st.markdown("**Resume Document**")
    replace_on_upload = st.checkbox("Replace previous resume on upload", value=True)
    uploaded = st.file_uploader(
        "Upload your resume (PDF, TXT, MD)",
        type=["pdf", "txt", "md"],
        help="Automatically extracts text & links and indexes them for Q&A.",
    )
    if uploaded is not None:
        upload_key = f"{uploaded.name}:{uploaded.size}:{replace_on_upload}"
        if st.session_state.get("last_uploaded_key") != upload_key:
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, uploaded.name)
                    with open(path, "wb") as f:
                        f.write(uploaded.getvalue())
                    with st.spinner(f"Reading and indexing {uploaded.name}..."):
                        n = rag.ingest_file(path, replace_all=replace_on_upload)
                st.session_state.last_uploaded_key = upload_key
                st.success(f"Indexed {n} sections from `{uploaded.name}`.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not index `{uploaded.name}`: `{exc}`")

    sources_info = database.list_sources(collection)
    if sources_info:
        for src in sources_info:
            sections_count = len([s for s in (src.get("sections") or []) if s])
            section_note = f" · {sections_count} sections" if sections_count else ""
            st.caption(f"📄 `{src['source']}` · {src['chunks']} chunks{section_note}")
    else:
        st.caption("No resume indexed yet.")

    with st.expander("RAG & model settings", expanded=False):
        source_options = ["All"] + [src["source"] for src in sources_info]
        selected_source = st.selectbox("Filter by document", source_options)
        available_sections = database.list_sections(
            collection,
            source=None if selected_source == "All" else selected_source,
        )
        selected_section = st.selectbox("Filter by section", ["All"] + available_sections)
        top_k = st.slider("Retrieved chunks (top_k)", 1, 10, config.TOP_K)
        show_sources = st.checkbox("Show resume sources in chat", value=False)

        if st.button("Re-ingest default resume", use_container_width=True):
            try:
                with st.spinner("Re-indexing default resume..."):
                    n = rag.ingest_file(config.DEFAULT_DATA_FILE, replace_all=True)
                st.success(f"Indexed {n} chunks.")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ingestion failed: `{exc}`")

        if st.button("Clear knowledge base", use_container_width=True):
            database.clear_collection(collection)
            st.session_state.pop("last_uploaded_key", None)
            st.rerun()

        st.caption(f"Model: `{config.LLM_MODEL}`")
        st.caption(f"Embeddings: `{config.EMBEDDING_MODEL}`")
        st.caption(f"Vector index: `{config.VECTOR_INDEX_NAME}`")

# Render existing conversation or welcome screen
if not st.session_state.messages:
    st.markdown(
        f"""
        <div class="hero-wrap">
            <div class="hero-badge">✦ Personal AI Assistant</div>
            <div class="hero-title">Hi, ask me anything about {config.CANDIDATE_NAME}</div>
            <div class="hero-subtitle">
                I answer questions using knowledge extracted from Adarsh's resume — including education,
                technical skills, internships, projects, and contact links.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prompts = [
        f"Who is {config.CANDIDATE_NAME}? Give a quick summary",
        "What is his educational background and CGPA?",
        "What are his strongest technical skills and AI experience?",
        "Tell me about his internships and work experience",
        "Walk me through his projects and tech stack",
        "How can I contact Adarsh or view his profiles?",
    ]
    for row_start in range(0, len(prompts), 3):
        cols = st.columns(3)
        for col, prompt in zip(cols, prompts[row_start : row_start + 3]):
            if col.button(prompt, use_container_width=True):
                st.session_state.pending_question = prompt
                st.rerun()
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if show_sources:
                _render_sources(msg.get("sources", []))

question = st.chat_input(f"Ask anything about {config.CANDIDATE_NAME}...")
pending_question = st.session_state.pop("pending_question", None)
if pending_question:
    question = pending_question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    database.save_chat_message(
        chat_collection,
        "user",
        question,
        session_id=st.session_state.session_id,
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        small_talk = rag.check_small_talk(question)
        if small_talk is not None:
            reply = small_talk
            sources: list[dict] = []
            st.markdown(reply)
        elif database.count_documents(collection) == 0:
            reply = "No resume is indexed yet. Open the sidebar and upload your resume PDF (or re-ingest the default resume)."
            sources = []
            st.markdown(reply)
        else:
            try:
                history = st.session_state.messages[:-1]
                sources = rag.retrieve(
                    question,
                    top_k=top_k,
                    memory=history,
                    source_filter=None if selected_source == "All" else selected_source,
                    section_filter=None if selected_section == "All" else selected_section,
                )
                placeholder = st.empty()
                reply = ""
                for token in rag.stream_answer(question, sources, memory=history):
                    reply += token
                    placeholder.markdown(reply + "▌")
                placeholder.markdown(reply)
            except Exception as exc:  # noqa: BLE001
                reply = f"Something went wrong while generating an answer: `{exc}`"
                sources = []
                st.markdown(reply)

        if show_sources:
            _render_sources(sources)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "sources": sources,
    })
    database.save_chat_message(
        chat_collection,
        "assistant",
        reply,
        sources,
        session_id=st.session_state.session_id,
    )
