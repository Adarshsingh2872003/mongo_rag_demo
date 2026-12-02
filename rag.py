"""RAG pipeline: ingest -> retrieve -> generate."""
import os
import re
from dataclasses import dataclass

from groq import Groq

import config
import database
from embeddings import chunk_text, embed_query, embed_texts
from pypdf import PdfReader

SYSTEM_PROMPT = (
    "You are a resume AI assistant answering questions using ONLY the provided resume context. "
    "Identify skills, experience, projects, education, certifications, and career details accurately. "
    "If the resume does not contain the answer, say that it is not mentioned in the resume. "
    "For education questions, include the institution, qualification, dates, and grades exactly as shown when available. "
    "Do not say education details are missing if they appear in the provided context. "
    "Be concise and cite the resume chunk numbers you relied on, like [1] or [2]."
)

EDUCATION_QUERY_TERMS = {
    "education", "educations", "degree", "degrees", "qualification", "qualifications",
    "academic", "academics", "university", "college", "school", "schools", "study",
}
EDUCATION_TEXT_PATTERN = re.compile(
    r"\b(education|bachelor|b\.?tech|engineering|university|college|"
    r"senior secondary|class xii|cgpa|graduation)\b",
    re.IGNORECASE,
)


@dataclass
class RAGResult:
    answer: str
    sources: list[dict]


# ---------------------------------------------------------------- ingestion
def ingest_file(path: str = config.DEFAULT_DATA_FILE) -> int:
    """Read a text or PDF file, chunk it, embed the chunks, and store them in MongoDB."""
    if os.path.splitext(path)[1].lower() == ".pdf":
        text = "\n".join(
            (page.extract_text() or "").strip()
            for page in PdfReader(path).pages
        )
    else:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

    chunks = chunk_text(text)
    if not chunks:
        return 0

    vectors = embed_texts(chunks)
    source = os.path.basename(path)
    docs = [
        {"text": chunk, "embedding": vec, "source": source, "chunk_index": i}
        for i, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]

    collection = database.get_collection()
    inserted = database.replace_source_documents(collection, source, docs)
    database.ensure_vector_index(collection)  # no-op if it already exists
    return inserted


# ---------------------------------------------------------------- retrieval
def retrieve(question: str, top_k: int = config.TOP_K) -> list[dict]:
    collection = database.get_collection()
    query_vector = embed_query(question)
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    if not words.intersection(EDUCATION_QUERY_TERMS):
        return database.vector_search(collection, query_vector, top_k=top_k)

    vector_results = database.vector_search(
        collection,
        query_vector,
        top_k=max(top_k * 5, 20),
    )
    results_by_chunk = {
        (chunk["source"], chunk["chunk_index"]): chunk
        for chunk in vector_results
    }
    for doc in collection.find(
        {"text": {"$regex": EDUCATION_TEXT_PATTERN.pattern, "$options": "i"}},
        {"_id": 0, "text": 1, "source": 1, "chunk_index": 1},
    ):
        results_by_chunk.setdefault(
            (doc["source"], doc["chunk_index"]),
            {**doc, "score": 0.0},
        )

    def education_rank(chunk: dict) -> tuple[int, float]:
        return len(EDUCATION_TEXT_PATTERN.findall(chunk["text"])), chunk["score"]

    return sorted(results_by_chunk.values(), key=education_rank, reverse=True)[:top_k]


# --------------------------------------------------------------- generation
def _build_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] (source: {c['source']})\n{c['text']}" for i, c in enumerate(chunks, 1))


def generate_answer(question: str, chunks: list[dict], memory: list[dict] | None = None) -> str:
    if not chunks:
        return "I couldn't find any relevant documents. Try ingesting data first."

    client = Groq(api_key=config.GROQ_API_KEY)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (memory or [])[-8:]:
        if msg.get("role") in {"user", "assistant"} and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({
        "role": "user",
        "content": f"Context:\n{_build_context(chunks)}\n\nQuestion: {question}",
    })
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        max_tokens=config.MAX_TOKENS,
        temperature=0.2,
        messages=messages,
    )
    return response.choices[0].message.content


def stream_answer(question: str, chunks: list[dict], memory: list[dict] | None = None):
    if not chunks:
        yield "I couldn't find any relevant resume information."
        return

    client = Groq(api_key=config.GROQ_API_KEY)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (memory or [])[-8:]:
        if msg.get("role") in {"user", "assistant"} and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({
        "role": "user",
        "content": f"Context:\n{_build_context(chunks)}\n\nQuestion: {question}",
    })

    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        max_tokens=config.MAX_TOKENS,
        temperature=0.2,
        stream=True,
        messages=messages,
    )
    for event in response:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def ask(question: str, top_k: int = config.TOP_K, memory: list[dict] | None = None) -> RAGResult:
    """Full RAG round trip."""
    chunks = retrieve(question, top_k=top_k)
    answer = generate_answer(question, chunks, memory=memory)
    return RAGResult(answer=answer, sources=chunks)
