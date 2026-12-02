"""Resume AI assistant built with Streamlit, MongoDB Atlas Vector Search, and Groq."""
import os
import tempfile

import streamlit as st

import config
import database
import rag

st.set_page_config(
    page_title="Resume AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #0f172a; }
    [data-testid="stHeader"] { background: rgba(15,23,42,0); }
    [data-testid="stSidebar"] { background: #111827; border-right: 1px solid #263244; }
    [data-testid="stChatMessage"] {
        border: 1px solid #263244;
        border-radius: 16px;
        margin-bottom: 10px;
        background: #172033;
    }
    .assistant-title { font-size: 2rem; font-weight: 750; color: #f8fafc; }
    .assistant-subtitle { color: #a7b0c0; margin-bottom: 1.2rem; }
    .resume-card {
        background: #172033;
        border: 1px solid #263244;
        border-radius: 14px;
        padding: 14px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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

if "messages" not in st.session_state:
    st.session_state.messages = database.load_chat_messages(chat_collection)

with st.sidebar:
    st.markdown("## Resume AI")
    st.caption("Grounded answers from Adarsh Singh's resume")
    st.divider()

    st.metric("Resume chunks", database.count_documents(collection))

    if st.button("Ingest resume PDF", use_container_width=True):
        with st.spinner("Reading, chunking, embedding, and storing resume..."):
            n = rag.ingest_file(config.DEFAULT_DATA_FILE)
        st.success(f"Stored {n} chunks.")
        st.rerun()

    uploaded = st.file_uploader("Upload another resume", type=["txt", "pdf"])
    if uploaded:
        if st.button("Ingest uploaded document", use_container_width=True):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, uploaded.name)
                with open(path, "wb") as f:
                    f.write(uploaded.getvalue())
                with st.spinner("Processing document..."):
                    n = rag.ingest_file(path)
            st.success(f"Stored {n} chunks from {uploaded.name}.")
            st.rerun()

    st.divider()
    top_k = st.slider("Retrieved sections", 1, 10, config.TOP_K)

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        database.clear_chat_history(chat_collection)
        st.rerun()

    if st.button("Clear resume database", use_container_width=True):
        database.clear_collection(collection)
        st.rerun()

    st.divider()
    st.caption(f"Model: `{config.LLM_MODEL}`")
    st.caption(f"Embeddings: `{config.EMBEDDING_MODEL}`")


st.markdown('<div class="assistant-title">Hi, I\'m your Resume Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="assistant-subtitle">Ask about experience, projects, skills, education, or qualifications.</div>',
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "✨"):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Resume references"):
                for i, source in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**[{i}]** score `{source['score']:.3f}` · "
                        f"{source['source']} · section #{source['chunk_index']}"
                    )
                    st.caption(source["text"])

if not st.session_state.messages:
    cols = st.columns(3)
    prompts = [
        "Summarize my resume",
        "What are my strongest technical skills?",
        "Describe my projects and their impact",
    ]
    for col, prompt in zip(cols, prompts):
        if col.button(prompt, use_container_width=True):
            st.session_state.pending_question = prompt
            st.rerun()

question = st.chat_input("Ask a question about the resume...")
pending_question = st.session_state.pop("pending_question", None)
if pending_question:
    question = pending_question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    database.save_chat_message(chat_collection, "user", question)

    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="✨"):
        if database.count_documents(collection) == 0:
            reply = "The resume database is empty. Select **Ingest resume PDF** in the sidebar first."
            sources = []
            st.markdown(reply)
        else:
            try:
                sources = rag.retrieve(question, top_k=top_k)
                placeholder = st.empty()
                reply = ""
                for token in rag.stream_answer(
                    question,
                    sources,
                    memory=st.session_state.messages[:-1],
                ):
                    reply += token
                    placeholder.markdown(reply + "▌")
                placeholder.markdown(reply)
            except Exception as exc:  # noqa: BLE001
                reply = f"Something went wrong: `{exc}`"
                sources = []
                st.markdown(reply)

        if sources:
            with st.expander("Resume references"):
                for i, source in enumerate(sources, 1):
                    st.markdown(
                        f"**[{i}]** score `{source['score']:.3f}` · "
                        f"{source['source']} · section #{source['chunk_index']}"
                    )
                    st.caption(source["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply,
        "sources": sources,
    })
    database.save_chat_message(chat_collection, "assistant", reply, sources)
