"""RAG pipeline: PDF/text extraction -> section-aware chunking + metadata -> metadata-filtered vector search -> Groq."""
from dataclasses import dataclass
from datetime import datetime, timezone
import os
import re

from groq import Groq
from pymongo.errors import PyMongoError
from pypdf import PdfReader

import config
import database
from embeddings import chunk_resume_sections, embed_texts

SYSTEM_PROMPT = (
    f"You are {config.CANDIDATE_NAME}'s personal AI assistant—clear, warm, articulate, and helpful, "
    "like ChatGPT or Claude.\n"
    "Anyone visiting (a recruiter, interviewer, peer, or Adarsh himself) may ask questions in "
    "first-person ('you', 'your', 'me', 'my') or third-person ('Adarsh', 'he', 'his', 'the candidate'). "
    f"Always understand these questions as asking about {config.CANDIDATE_NAME} based on the provided resume context.\n\n"
    "Guidelines:\n"
    "1. Ground every factual claim ONLY in the provided resume context and conversation history. "
    "Never invent companies, dates, degrees, grades, projects, skills, or URLs.\n"
    "2. Write naturally and conversationally, just like ChatGPT or Claude: start with a clear, direct "
    "opening sentence, organize details cleanly with short paragraphs or well-formatted bullet points, "
    "and highlight key titles, institutions, dates, technologies, and grades/CGPA in bold.\n"
    "3. Do NOT clutter sentences with bracketed citation tags like [1] or [2] (the interface displays "
    "source references separately below your reply).\n"
    "4. When asked about education, skills, internships, or projects, provide all relevant details "
    "present in the context cleanly (institutions, degrees, dates, CGPA/scores, tech stacks, impact).\n"
    "5. If the resume context genuinely does not contain the answer, politely say so and suggest "
    "what you can answer from the resume (background, technical skills, internships, projects, education, contact links)."
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does",
    "for", "from", "give", "has", "have", "he", "her", "his", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "our", "tell", "that", "the", "their", "them", "they",
    "this", "to", "us", "was", "what", "when", "where", "which", "who", "why", "with",
    "would", "you", "your", "yourself", "about", "describe", "explain", "list", "show",
}

_FOLLOWUP_PRONOUNS = {
    "it", "its", "that", "this", "those", "these", "there", "they", "them",
    "more", "else", "details", "elaborate", "explain",
}

_SECTION_INTENT_KEYWORDS: dict[str, set[str]] = {
    "Profile & Contact": {
        "name", "who", "location", "city", "noida", "phone", "mobile", "number",
        "contact", "email", "linkedin", "github", "leetcode", "profile", "reach",
    },
    "Contact & Links": {
        "contact", "email", "mail", "linkedin", "github", "leetcode", "link",
        "links", "url", "demo", "portfolio", "reach", "connect",
    },
    "Professional Summary": {
        "summary", "overview", "about", "background", "yourself", "himself",
        "introduce", "introduction", "bio", "who", "seeking", "role", "roles",
    },
    "Technical Skills": {
        "skill", "skills", "tech", "stack", "technology", "technologies",
        "language", "languages", "framework", "frameworks", "tool", "tools",
        "database", "databases", "frontend", "backend", "mern", "ai", "rag",
        "langchain", "gemini", "chromadb", "mongodb", "react", "node", "express",
    },
    "Experience": {
        "experience", "experiences", "internship", "internships", "intern",
        "work", "worked", "working", "company", "companies", "job", "jobs",
        "career", "rootvestors", "edunanta", "zenexim", "dijkstra",
    },
    "Projects": {
        "project", "projects", "built", "build", "made", "created", "developed",
        "shopverse", "ecommerce", "chatbot", "assistant", "portfolio", "demo",
    },
    "Education": {
        "education", "educations", "educational", "degree", "degrees", "qualification",
        "qualifications", "academic", "academics", "university", "college", "institute",
        "school", "schools", "schooling", "study", "studied", "studying", "cgpa", "gpa",
        "btech", "b.tech", "bachelor", "masters", "mca", "bca", "graduation", "graduated",
        "graduate", "senior", "secondary", "intermediate", "matriculation", "xii", "12th",
        "10th", "prayagraj", "percentage", "grade", "grades", "marks", "score", "coursework",
    },
}

# Fallback content patterns so relevant chunks are boosted even if section headers were missed.
_SECTION_CONTENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "Education": re.compile(
        r"\b(education|bachelor|b\.?tech|m\.?tech|b\.?c\.?a|m\.?c\.?a|university|"
        r"college|institute|senior\s+secondary|class\s*(?:xii|x)|cgpa|gpa|graduation|degree)\b",
        re.IGNORECASE,
    ),
    "Experience": re.compile(
        r"\b(internship|intern|experience|edunanta|rootvestors|zenexim|present)\b",
        re.IGNORECASE,
    ),
    "Projects": re.compile(
        r"\b(projects?|shopverse|chatbot|live\s+demo)\b",
        re.IGNORECASE,
    ),
    "Technical Skills": re.compile(
        r"\b(technical\s+skills|programming\s+languages|frontend|backend|databases|core\s+concepts)\b",
        re.IGNORECASE,
    ),
    "Contact & Links": re.compile(
        r"(mailto:|https?://|github|linkedin|leetcode|\+\d{2}\s*\d)",
        re.IGNORECASE,
    ),
}

_OVERVIEW_TERMS = {
    "summarize", "summary", "overview", "background", "introduce", "introduction",
    "resume", "cv", "yourself", "himself", "hire", "fit", "profile",
}

_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|hii+|good\s+(?:morning|afternoon|evening)|namaste)[!.,\s]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(
    r"^\s*(?:thanks|thank\s+you|thx|ty|appreciated)[!.,\s]*$",
    re.IGNORECASE,
)


@dataclass
class RAGResult:
    answer: str
    sources: list[dict]


def _resolve_pdf_obj(obj):
    return obj.get_object() if hasattr(obj, "get_object") else obj


def extract_document_text(path: str) -> str:
    """Extract text (and PDF link annotations) from a .pdf or text/markdown file."""
    ext = os.path.splitext(path)[1].lower()
    if ext != ".pdf":
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    reader = PdfReader(path)
    page_texts: list[str] = []
    uris: list[str] = []
    seen_uris: set[str] = set()

    for page in reader.pages:
        extracted = (page.extract_text() or "").strip()
        if extracted:
            page_texts.append(extracted)

        annots = page.get("/Annots") or []
        for annot in annots:
            annot_obj = _resolve_pdf_obj(annot)
            if not hasattr(annot_obj, "get"):
                continue
            action = _resolve_pdf_obj(annot_obj.get("/A"))
            if not action or not hasattr(action, "get"):
                continue
            uri = action.get("/URI")
            if uri:
                uri_str = str(uri).strip()
                if uri_str and uri_str not in seen_uris:
                    seen_uris.add(uri_str)
                    uris.append(uri_str)

    full_text = "\n".join(page_texts)
    if uris:
        links_block = "\n".join(f"- {uri}" for uri in uris)
        full_text = f"{full_text}\n\nContact & Links\n{links_block}"
    return full_text


# ---------------------------------------------------------------- ingestion
def _infer_candidate_name(text: str, source: str) -> str:
    """Infer candidate name from document header when uploading non-default resumes."""
    if source == os.path.basename(config.DEFAULT_DATA_FILE):
        return config.CANDIDATE_NAME
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if len(line) <= 45 and not re.search(r"[@\d:/\\|]", line):
            words = line.split()
            if 1 <= len(words) <= 4 and all(w.replace(".", "").isalpha() for w in words):
                return line
        break
    return config.CANDIDATE_NAME


def build_chunk_documents(
    chunk_items: list[dict[str, str]],
    vectors: list[list[float]],
    source: str,
    candidate: str,
) -> list[dict]:
    """Attach embeddings and structured filterable metadata to each chunk document."""
    has_resume_sections = any(item["section"] != "General" for item in chunk_items)
    doc_type = "resume" if has_resume_sections else "document"
    ingested_at = datetime.now(timezone.utc).isoformat()

    docs: list[dict] = []
    for i, (item, vec) in enumerate(zip(chunk_items, vectors)):
        section = item["section"]
        text = item["text"]
        metadata = {
            "source": source,
            "section": section,
            "candidate": candidate,
            "doc_type": doc_type,
            "chunk_index": i,
            "char_count": len(text),
            "ingested_at": ingested_at,
        }
        docs.append({
            "text": text,
            "embedding": vec,
            "source": source,
            "section": section,
            "candidate": candidate,
            "doc_type": doc_type,
            "chunk_index": i,
            "metadata": metadata,
        })
    return docs


def ingest_file(path: str = config.DEFAULT_DATA_FILE, replace_all: bool = False) -> int:
    """Read a resume/document, chunk by section, embed (384-dim), and store with metadata in MongoDB."""
    text = extract_document_text(path)
    chunk_items = chunk_resume_sections(text)
    if not chunk_items:
        return 0

    vectors = embed_texts([item["text"] for item in chunk_items])
    source = os.path.basename(path)
    candidate = _infer_candidate_name(text, source)
    docs = build_chunk_documents(chunk_items, vectors, source=source, candidate=candidate)

    collection = database.get_collection()
    if replace_all:
        database.clear_collection(collection)
    inserted = database.replace_source_documents(collection, source, docs)
    database.ensure_vector_index(collection)
    return inserted


def ensure_default_ingested() -> int:
    """Auto-ingest the bundled default resume if the knowledge base is empty."""
    collection = database.get_collection()
    if database.count_documents(collection) > 0:
        return 0
    if not os.path.exists(config.DEFAULT_DATA_FILE):
        return 0
    return ingest_file(config.DEFAULT_DATA_FILE)


# ---------------------------------------------------------------- retrieval
def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _build_retrieval_queries(question: str, memory: list[dict] | None) -> list[str]:
    tokens = _tokenize(question)
    is_followup = len(tokens) <= 7 or bool(tokens.intersection(_FOLLOWUP_PRONOUNS))
    if not (memory and is_followup):
        return [question]

    recent_user_turns = [
        msg["content"].strip()
        for msg in memory
        if msg.get("role") == "user" and msg.get("content")
    ]
    if not recent_user_turns:
        return [question]

    contextual = f"{recent_user_turns[-1]} {question}"
    return [question, contextual]


def rank_chunks_hybrid(
    question: str,
    vector_candidates: list[dict],
    all_chunks: list[dict],
    top_k: int = config.TOP_K,
) -> list[dict]:
    """Combine vector similarity with keyword overlap, section intent, and content patterns."""
    query_tokens = _tokenize(question)
    meaningful_tokens = query_tokens - _STOPWORDS

    matched_sections = {
        section
        for section, keywords in _SECTION_INTENT_KEYWORDS.items()
        if query_tokens.intersection(keywords)
    }

    effective_k = max(top_k, 6) if query_tokens.intersection(_OVERVIEW_TERMS) else top_k

    merged: dict[tuple[str, int], dict] = {}
    for chunk in vector_candidates:
        key = (chunk["source"], chunk["chunk_index"])
        existing = merged.get(key)
        if existing is None or chunk.get("score", 0.0) > existing.get("score", 0.0):
            merged[key] = dict(chunk)

    for chunk in all_chunks:
        key = (chunk["source"], chunk["chunk_index"])
        merged.setdefault(key, {**chunk, "score": 0.0})

    scored: list[tuple[float, dict]] = []
    for chunk in merged.values():
        chunk_text = chunk.get("text", "")
        vector_score = float(chunk.get("score", 0.0))
        chunk_tokens = _tokenize(chunk_text)
        section_name = chunk.get("section", "")

        keyword_hits = len(meaningful_tokens.intersection(chunk_tokens)) if meaningful_tokens else 0
        keyword_ratio = (keyword_hits / len(meaningful_tokens)) if meaningful_tokens else 0.0

        section_boost = 0.35 if section_name in matched_sections else 0.0
        content_boost = 0.0
        for intent_section in matched_sections:
            pattern = _SECTION_CONTENT_PATTERNS.get(intent_section)
            if pattern and pattern.search(chunk_text):
                content_boost = max(content_boost, 0.30)

        overview_boost = (
            0.20
            if (query_tokens.intersection(_OVERVIEW_TERMS) and section_name in {"Profile & Contact", "Professional Summary"})
            else 0.0
        )

        combined = vector_score + (0.25 * keyword_ratio) + max(section_boost, content_boost) + overview_boost
        if combined == 0.0:
            continue

        display_chunk = dict(chunk)
        if vector_score == 0.0:
            display_chunk["score"] = round(min(0.99, combined), 4)
        scored.append((combined, display_chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:effective_k]]


def build_metadata_filter(
    question: str,
    source_filter: str | None = None,
    section_filter: str | None = None,
    candidate_filter: str | None = None,
    auto_section: bool = True,
) -> dict:
    """Build a MongoDB Atlas $vectorSearch metadata filter from explicit filters and query intent."""
    conditions: list[dict] = []
    if source_filter:
        conditions.append({"source": source_filter})
    if candidate_filter:
        conditions.append({"candidate": candidate_filter})

    if section_filter:
        conditions.append({"section": section_filter})
    elif auto_section:
        query_tokens = _tokenize(question)
        if not query_tokens.intersection(_OVERVIEW_TERMS):
            matched_sections = sorted(
                section
                for section, keywords in _SECTION_INTENT_KEYWORDS.items()
                if query_tokens.intersection(keywords)
            )
            if matched_sections:
                conditions.append({"section": {"$in": matched_sections}})

    if not conditions:
        return {}
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _matches_explicit_filter(
    chunk: dict,
    source_filter: str | None = None,
    section_filter: str | None = None,
    candidate_filter: str | None = None,
) -> bool:
    if source_filter and chunk.get("source") != source_filter:
        return False
    if section_filter and chunk.get("section") != section_filter:
        return False
    if candidate_filter and chunk.get("candidate") != candidate_filter:
        return False
    return True


def retrieve(
    question: str,
    top_k: int = config.TOP_K,
    memory: list[dict] | None = None,
    source_filter: str | None = None,
    section_filter: str | None = None,
    candidate_filter: str | None = None,
) -> list[dict]:
    """Retrieve relevant chunks using MongoDB metadata filtering + $vectorSearch + hybrid ranking."""
    collection = database.get_collection()
    queries = _build_retrieval_queries(question, memory)
    combined_query = " ".join(queries)
    vectors = embed_texts(queries)

    explicit_filter = build_metadata_filter(
        combined_query,
        source_filter=source_filter,
        section_filter=section_filter,
        candidate_filter=candidate_filter,
        auto_section=False,
    )
    smart_filter = build_metadata_filter(
        combined_query,
        source_filter=source_filter,
        section_filter=section_filter,
        candidate_filter=candidate_filter,
        auto_section=True,
    )

    vector_candidates: list[dict] = []
    candidate_k = max(top_k * 3, 15)
    try:
        for vec in vectors:
            vector_candidates.extend(
                database.vector_search(
                    collection,
                    vec,
                    top_k=candidate_k,
                    metadata_filter=smart_filter or None,
                )
            )
        # Broaden to explicit-only filter if auto-section pre-filtering returned too few chunks.
        if smart_filter != explicit_filter and len(vector_candidates) < top_k:
            for vec in vectors:
                vector_candidates.extend(
                    database.vector_search(
                        collection,
                        vec,
                        top_k=candidate_k,
                        metadata_filter=explicit_filter or None,
                    )
                )
    except PyMongoError:
        # Graceful fallback if the Atlas index hasn't finished adding filter fields yet.
        try:
            vector_candidates = []
            for vec in vectors:
                raw = database.vector_search(collection, vec, top_k=candidate_k)
                vector_candidates.extend(
                    c for c in raw
                    if _matches_explicit_filter(c, source_filter, section_filter, candidate_filter)
                )
        except PyMongoError:
            vector_candidates = []

    all_chunks = database.fetch_all_chunks(
        collection,
        metadata_filter=explicit_filter or None,
    )
    return rank_chunks_hybrid(
        question=combined_query,
        vector_candidates=vector_candidates,
        all_chunks=all_chunks,
        top_k=top_k,
    )


# --------------------------------------------------------------- conversational helpers
def check_small_talk(question: str) -> str | None:
    """Return a natural ChatGPT/Claude-style reply for pure greetings or thanks."""
    if _GREETING_RE.match(question):
        return (
            f"Hi! I'm **{config.CANDIDATE_NAME}'s AI Assistant**.\n\n"
            "You can ask me anything about Adarsh's background—such as his **education**, "
            "**technical skills**, **internships**, **projects**, or **contact links**. "
            "What would you like to know?"
        )
    if _THANKS_RE.match(question):
        return (
            f"You're very welcome! Feel free to ask if you'd like to explore anything else about "
            f"{config.CANDIDATE_NAME}'s experience, projects, or background."
        )
    return None


# --------------------------------------------------------------- generation
def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata") or {}
        section = chunk.get("section") or meta.get("section")
        candidate = chunk.get("candidate") or meta.get("candidate")
        meta_parts = [f"source: {chunk['source']}"]
        if candidate:
            meta_parts.append(f"candidate: {candidate}")
        if section:
            meta_parts.append(f"section: {section}")
        parts.append(f"[{i}] ({' | '.join(meta_parts)})\n{chunk['text']}")
    return "\n\n".join(parts)


def _prepare_messages(
    question: str,
    chunks: list[dict],
    memory: list[dict] | None = None,
) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in (memory or [])[-8:]:
        if msg.get("role") in {"user", "assistant"} and msg.get("content"):
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({
        "role": "user",
        "content": f"Resume Context:\n{_build_context(chunks)}\n\nQuestion: {question}",
    })
    return messages


def generate_answer(question: str, chunks: list[dict], memory: list[dict] | None = None) -> str:
    small_talk = check_small_talk(question)
    if small_talk is not None:
        return small_talk
    if not chunks:
        return (
            f"I couldn't find details about that in {config.CANDIDATE_NAME}'s resume. "
            "Try asking about his education, technical skills, internships, projects, or contact details."
        )

    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        max_tokens=config.MAX_TOKENS,
        temperature=0.3,
        messages=_prepare_messages(question, chunks, memory),
    )
    return response.choices[0].message.content or ""


def stream_answer(question: str, chunks: list[dict], memory: list[dict] | None = None):
    small_talk = check_small_talk(question)
    if small_talk is not None:
        yield small_talk
        return
    if not chunks:
        yield (
            f"I couldn't find details about that in {config.CANDIDATE_NAME}'s resume. "
            "Try asking about his education, technical skills, internships, projects, or contact details."
        )
        return

    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        max_tokens=config.MAX_TOKENS,
        temperature=0.3,
        stream=True,
        messages=_prepare_messages(question, chunks, memory),
    )
    for event in response:
        if event.choices and event.choices[0].delta.content:
            yield event.choices[0].delta.content


def ask(
    question: str,
    top_k: int = config.TOP_K,
    memory: list[dict] | None = None,
    source_filter: str | None = None,
    section_filter: str | None = None,
    candidate_filter: str | None = None,
) -> RAGResult:
    """Full RAG round trip."""
    small_talk = check_small_talk(question)
    if small_talk is not None:
        return RAGResult(answer=small_talk, sources=[])

    chunks = retrieve(
        question,
        top_k=top_k,
        memory=memory,
        source_filter=source_filter,
        section_filter=section_filter,
        candidate_filter=candidate_filter,
    )
    answer = generate_answer(question, chunks, memory=memory)
    return RAGResult(answer=answer, sources=chunks)
