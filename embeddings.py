"""Text cleaning, section-aware resume chunking, and local embedding generation."""
from functools import lru_cache
import re

import config

# Map normalized resume headings to canonical section labels.
_SECTION_ALIASES: dict[str, str] = {
    "professional summary": "Professional Summary",
    "career summary": "Professional Summary",
    "summary": "Professional Summary",
    "career objective": "Professional Summary",
    "objective": "Professional Summary",
    "about": "Professional Summary",
    "about me": "Professional Summary",
    "profile": "Professional Summary",
    "technical skills": "Technical Skills",
    "skills": "Technical Skills",
    "core competencies": "Technical Skills",
    "technologies": "Technical Skills",
    "tools & technologies": "Technical Skills",
    "internship experience": "Experience",
    "internships": "Experience",
    "work experience": "Experience",
    "work history": "Experience",
    "professional experience": "Experience",
    "experience": "Experience",
    "employment": "Experience",
    "projects": "Projects",
    "personal projects": "Projects",
    "key projects": "Projects",
    "academic projects": "Projects",
    "education": "Education",
    "educational background": "Education",
    "educational qualifications": "Education",
    "academic background": "Education",
    "academic qualifications": "Education",
    "academics": "Education",
    "qualifications": "Education",
    "scholastic details": "Education",
    "certifications": "Certifications",
    "certificates": "Certifications",
    "licenses": "Certifications",
    "achievements": "Achievements",
    "awards": "Achievements",
    "honors": "Achievements",
    "contact & links": "Contact & Links",
    "contact": "Contact & Links",
    "contact information": "Contact & Links",
    "links": "Contact & Links",
}

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-–—•*]|\d+\.)\s+")
_PRIVATE_USE_RE = re.compile(r"[\uE000-\uF8FF]")


@lru_cache(maxsize=1)
def _get_model():
    """Load lightweight ONNX FastEmbed model (with sentence-transformers fallback if installed)."""
    try:
        from fastembed import TextEmbedding

        return ("fastembed", TextEmbedding(model_name=config.EMBEDDING_MODEL))
    except ImportError:
        from sentence_transformers import SentenceTransformer

        return ("sentence_transformers", SentenceTransformer(config.EMBEDDING_MODEL))


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many texts at once (used during ingestion)."""
    if not texts:
        return []
    backend, model = _get_model()
    if backend == "fastembed":
        vectors = list(model.embed(texts))
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([text])[0]


def clean_extracted_text(text: str) -> str:
    """Normalize line endings and strip PDF private-use icon glyphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _PRIVATE_USE_RE.sub(" ", text)
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in cleaned_lines if line)


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if cut > chunk_size * 0.5:
                end = start + cut + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return chunks


def _match_section_heading(line: str) -> str | None:
    cleaned = re.sub(r"[:\-–—_|\s]+$", "", line).strip()
    cleaned = re.sub(r"^[:\-–—_|\s]+", "", cleaned).strip()
    normalized = cleaned.lower()
    if normalized in _SECTION_ALIASES:
        return _SECTION_ALIASES[normalized]

    # Collapse letter-spaced headings common in PDFs (e.g., "E D U C A T I O N").
    if re.fullmatch(r"(?:[A-Za-z]\s+){2,}[A-Za-z]", cleaned):
        collapsed = cleaned.replace(" ", "").lower()
        return _SECTION_ALIASES.get(collapsed)
    return None


def _split_into_entry_blocks(lines: list[str]) -> list[str]:
    """Group multi-line resume entries (e.g., one project or internship + its bullets)."""
    blocks: list[str] = []
    current: list[str] = []
    saw_bullet = False

    for line in lines:
        is_bullet = bool(_BULLET_PREFIX_RE.match(line))
        if current and saw_bullet and not is_bullet:
            blocks.append("\n".join(current))
            current = [line]
            saw_bullet = False
        else:
            current.append(line)
            if is_bullet:
                saw_bullet = True

    if current:
        blocks.append("\n".join(current))
    return blocks


def chunk_resume_sections(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict[str, str]]:
    """Split a resume into section-labeled chunks, falling back to chunk_text for generic docs."""
    cleaned = clean_extracted_text(text)
    if not cleaned:
        return []

    sections: list[tuple[str, list[str]]] = []
    current_section = "Profile & Contact"
    current_lines: list[str] = []
    recognized_headings = 0

    for line in cleaned.split("\n"):
        matched = _match_section_heading(line)
        if matched:
            recognized_headings += 1
            if current_lines:
                sections.append((current_section, current_lines))
            current_section = matched
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    if recognized_headings < 2:
        return [{"section": "General", "text": chunk} for chunk in chunk_text(cleaned, chunk_size, overlap)]

    chunks: list[dict[str, str]] = []
    for section_name, lines in sections:
        section_text = "\n".join(lines).strip()
        if not section_text:
            continue

        prefix = f"[Section: {section_name}]\n"
        if len(prefix) + len(section_text) <= chunk_size:
            chunks.append({"section": section_name, "text": f"{prefix}{section_text}"})
            continue

        # Pack entry blocks (e.g., individual projects or internships) without splitting bullets.
        blocks = _split_into_entry_blocks(lines)
        buffer: list[str] = []
        buffer_len = len(prefix)

        for block in blocks:
            if len(prefix) + len(block) > chunk_size:
                if buffer:
                    chunks.append({"section": section_name, "text": prefix + "\n".join(buffer)})
                    buffer = []
                    buffer_len = len(prefix)
                for sub_chunk in chunk_text(block, max(chunk_size - len(prefix), 200), overlap):
                    chunks.append({"section": section_name, "text": f"{prefix}{sub_chunk}"})
                continue

            added_len = len(block) + (1 if buffer else 0)
            if buffer and buffer_len + added_len > chunk_size:
                chunks.append({"section": section_name, "text": prefix + "\n".join(buffer)})
                buffer = [block]
                buffer_len = len(prefix) + len(block)
            else:
                buffer.append(block)
                buffer_len += added_len

        if buffer:
            chunks.append({"section": section_name, "text": prefix + "\n".join(buffer)})

    return chunks
