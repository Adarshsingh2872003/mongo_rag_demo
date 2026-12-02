# Adarsh Singh — Personal AI Resume Assistant (MongoDB RAG)

A personal AI assistant powered by **Retrieval-Augmented Generation (RAG)** using **MongoDB Atlas Vector Search**, **SentenceTransformers** (`all-MiniLM-L6-v2`), **Groq**, and **Streamlit**. Anyone visiting (recruiters, interviewers, peers) can ask questions about Adarsh Singh and get accurate, cited answers grounded in his resume (`data/Adarsh_Singh.pdf`).

## RAG Workflow

1. **Document & Link Extraction (`rag.extract_document_text`)**:
   Extracts text from PDF/text files and reads PDF link annotations (`/Annots` URIs such as Email, LinkedIn, GitHub, LeetCode, and project Live Demo links).
2. **Section-Aware Chunking (`embeddings.chunk_resume_sections`)**:
   Splits the resume along logical sections (`Profile & Contact`, `Professional Summary`, `Technical Skills`, `Experience`, `Projects`, `Education`, `Contact & Links`) and keeps individual entries intact instead of cutting mid-bullet. Falls back to overlapping character chunking for generic documents.
3. **Local Embeddings & Vector Indexing (`embeddings.py`, `database.py`)**:
   Embeds chunks locally with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) and stores them in MongoDB Atlas with a `vectorSearch` index.
4. **Conversational Hybrid Retrieval (`rag.retrieve`)**:
   Expands pronoun follow-up queries using recent conversation turns, runs MongoDB `$vectorSearch`, and merges results with keyword and resume-section intent scoring.
5. **Grounded Generation (`rag.stream_answer` / `rag.generate_answer`)**:
   Prompts the Groq LLM to answer strictly from retrieved resume chunks (handling both `"you/your"` and `"Adarsh/he/his"` phrasings) with inline `[1]`, `[2]` citations and per-session chat history isolation.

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
