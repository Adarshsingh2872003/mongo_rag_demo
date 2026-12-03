"""Unit tests for resume extraction, section-aware chunking, hybrid retrieval, and small talk."""
import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config  # noqa: E402
import database  # noqa: E402
from embeddings import chunk_resume_sections  # noqa: E402
import rag  # noqa: E402


class TestResumeRAG(unittest.TestCase):
    def test_extract_resume_pdf(self) -> None:
        text = rag.extract_document_text(config.DEFAULT_DATA_FILE)
        for expected in [
            "Adarsh Singh",
            "Technical Skills",
            "RootVestors",
            "ZenExim",
            "ShopVerse",
            "RAG AI Chatbot",
            "United College of Engineering and Research",
            "7.6",
        ]:
            self.assertIn(expected, text)

    def test_section_aware_chunking_preserves_sections(self) -> None:
        text = rag.extract_document_text(config.DEFAULT_DATA_FILE)
        chunks = chunk_resume_sections(text)
        self.assertGreaterEqual(len(chunks), 5)

        sections = {chunk["section"] for chunk in chunks}
        self.assertTrue({"Professional Summary", "Technical Skills", "Experience", "Projects", "Education"}.issubset(sections))

        for chunk in chunks:
            if chunk["section"] != "General":
                self.assertTrue(chunk["text"].startswith(f"[Section: {chunk['section']}]"))

    def test_hybrid_ranking_and_followup_query_expansion(self) -> None:
        sample_chunks = [
            {
                "source": "Adarsh_Singh.pdf",
                "chunk_index": 0,
                "section": "Technical Skills",
                "text": "[Section: Technical Skills]\nProgramming Languages: JavaScript, C++, SQL\nAI: LangChain, RAG, ChromaDB",
            },
            {
                "source": "Adarsh_Singh.pdf",
                "chunk_index": 1,
                "section": "Education",
                "text": "[Section: Education]\nUnited College of Engineering and Research\nB.Tech CSE CGPA: 7.6",
            },
            {
                "source": "Adarsh_Singh.pdf",
                "chunk_index": 2,
                "section": "Projects",
                "text": "[Section: Projects]\nShopVerse - E-commerce Web Application using MERN Stack and JWT",
            },
        ]

        edu_ranked = rag.rank_chunks_hybrid(
            question="What is his CGPA and college?",
            vector_candidates=[],
            all_chunks=sample_chunks,
            top_k=2,
        )
        self.assertEqual(edu_ranked[0]["section"], "Education")

        queries = rag._build_retrieval_queries(
            "What tech stack did he use there?",
            memory=[{"role": "user", "content": "Tell me about ShopVerse"}],
        )
        self.assertEqual(len(queries), 2)
        self.assertIn("ShopVerse", queries[1])

    def test_spaced_headings_and_education_content_fallback(self) -> None:
        spaced_resume = (
            "Adarsh Singh\n"
            "S U M M A R Y\n"
            "Full stack AI developer.\n"
            "E D U C A T I O N\n"
            "United College of Engineering and Research, Prayagraj\n"
            "B.Tech in Computer Science and Engineering (2022 - 2026) CGPA: 7.6\n"
        )
        chunks = chunk_resume_sections(spaced_resume)
        sections = {chunk["section"] for chunk in chunks}
        self.assertIn("Education", sections)

        unlabeled_chunks = [
            {
                "source": "uploaded.pdf",
                "chunk_index": 0,
                "section": "General",
                "text": "Projects: ShopVerse MERN e-commerce web app with JWT auth.",
            },
            {
                "source": "uploaded.pdf",
                "chunk_index": 1,
                "section": "General",
                "text": "United College of Engineering and Research - B.Tech CSE (2022-2026) CGPA 7.6",
            },
        ]
        for query in ["what is my education?", "where did I study?", "tell me about my qualification"]:
            ranked = rag.rank_chunks_hybrid(
                question=query,
                vector_candidates=[],
                all_chunks=unlabeled_chunks,
                top_k=1,
            )
            self.assertEqual(ranked[0]["chunk_index"], 1)

    def test_small_talk_detection(self) -> None:
        self.assertIsNotNone(rag.check_small_talk("Hi!"))
        self.assertIsNotNone(rag.check_small_talk("Thank you"))
        self.assertIsNone(rag.check_small_talk("Who is Adarsh Singh?"))

    def test_metadata_organization_and_vector_filter(self) -> None:
        chunk_items = [
            {"section": "Education", "text": "[Section: Education]\nB.Tech CSE, CGPA: 7.6"},
            {"section": "Projects", "text": "[Section: Projects]\nShopVerse MERN App"},
        ]
        vectors = [[0.1] * config.EMBEDDING_DIM, [0.2] * config.EMBEDDING_DIM]
        docs = rag.build_chunk_documents(
            chunk_items=chunk_items,
            vectors=vectors,
            source="Adarsh_Singh.pdf",
            candidate="Adarsh Singh",
        )
        self.assertEqual(docs[0]["section"], "Education")
        self.assertEqual(docs[0]["doc_type"], "resume")
        self.assertEqual(docs[0]["metadata"]["candidate"], "Adarsh Singh")
        self.assertEqual(len(docs[0]["embedding"]), config.EMBEDDING_DIM)

        edu_filter = rag.build_metadata_filter("What is his education?")
        self.assertEqual(edu_filter, {"section": {"$in": ["Education"]}})

        combined_filter = rag.build_metadata_filter(
            "What is his CGPA?",
            source_filter="Adarsh_Singh.pdf",
        )
        self.assertEqual(
            combined_filter,
            {"$and": [{"source": "Adarsh_Singh.pdf"}, {"section": {"$in": ["Education"]}}]},
        )

        overview_filter = rag.build_metadata_filter("Who is Adarsh Singh? Give a summary")
        self.assertEqual(overview_filter, {})

        index_def = database.get_vector_index_definition()
        filter_paths = {f["path"] for f in index_def["fields"] if f["type"] == "filter"}
        self.assertEqual(filter_paths, {"source", "section", "candidate", "doc_type"})

        captured_pipelines = []

        class _StubCollection:
            def aggregate(self, pipeline):
                captured_pipelines.append(pipeline)
                return []

        database.vector_search(_StubCollection(), [0.0] * config.EMBEDDING_DIM, top_k=3, metadata_filter=edu_filter)
        self.assertEqual(captured_pipelines[0][0]["$vectorSearch"]["filter"], edu_filter)


if __name__ == "__main__":
    unittest.main()
