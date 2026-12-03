# Adarsh Singh — Personal AI Resume Assistant (MongoDB RAG)

A personal AI assistant powered by **Retrieval-Augmented Generation (RAG)** using **MongoDB Atlas Vector Search (with metadata filtering)**, **FastEmbed** (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions), **Groq**, and **Streamlit**. Anyone visiting (recruiters, interviewers, peers) can ask questions about Adarsh Singh and get natural, accurate answers grounded in his resume (`data/Adarsh_Singh.pdf`).

## RAG Workflow

`PDF → Chunks → all-MiniLM-L6-v2 (384 dims) → MongoDB (Embedding + Text + Metadata) → Metadata Filtering + Vector Search → Relevant Chunks → Groq LLM`

1. **Document & Link Extraction (`rag.extract_document_text`)**:
   Extracts text from PDF/text files and reads PDF link annotations (`/Annots` URIs such as Email, LinkedIn, GitHub, LeetCode, and project Live Demo links).
2. **Section-Aware Chunking (`embeddings.chunk_resume_sections`)**:
   Splits the resume along logical sections (`Profile & Contact`, `Professional Summary`, `Technical Skills`, `Experience`, `Projects`, `Education`, `Contact & Links`) and keeps individual entries intact instead of cutting mid-bullet. Falls back to overlapping character chunking for generic documents.
3. **384-Dim Embeddings & MongoDB Metadata Storage (`embeddings.py`, `rag.build_chunk_documents`, `database.py`)**:
   Embeds chunks locally with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions via `fastembed`) and stores `embedding`, `text`, top-level filterable metadata (`source`, `section`, `candidate`, `doc_type`), and a structured `metadata` object in MongoDB Atlas with `vectorSearch` filter fields indexed.
4. **Metadata Filtering + Vector Search (`rag.build_metadata_filter`, `rag.retrieve`)**:
   Infers section intent from the query (e.g., `Education`, `Projects`, `Experience`, `Technical Skills`) and combines explicit document/section filters with Atlas `$vectorSearch` pre-filtering and hybrid ranking.
5. **Grounded Generation (`rag.stream_answer` / `rag.generate_answer`)**:
   Streams natural ChatGPT/Claude-style answers via Groq strictly from the retrieved chunks (handling both `"you/your"` and `"Adarsh/he/his"` phrasings) with per-session chat history isolation.

## Setup

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in `MONGODB_URI` and `GROQ_API_KEY`.
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
   On first launch, the app automatically indexes `data/Adarsh_Singh.pdf` if the MongoDB collection is empty.

## Tests

Run the unit tests (no MongoDB or Groq connection required):
```bash
python -m unittest discover -s tests
```
