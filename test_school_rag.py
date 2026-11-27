"""Self-check test suite for School Campus Operations RAG system.

Run with: python test_school_rag.py
"""

import os
from src.rag_engine import SchoolCampusRAG


def test_multi_format_loading():
    base_dir = os.path.dirname(__file__)
    kb_dir = os.path.join(base_dir, "knowledge_base")

    rag = SchoolCampusRAG(kb_dir=kb_dir)
    file_types = {c["file_type"] for c in rag.chunks}

    assert "markdown" in file_types, "Markdown chunks missing"
    assert "csv" in file_types, "CSV tabular chunks missing"
    assert "text" in file_types, "Text chunks missing"
    assert "pdf" in file_types, "PDF chunks missing"
    print(f"[PASS] 1. Multi-format ingestion passed (Formats: {file_types}).")


def test_pdf_page_tracking_and_csv_serialization():
    base_dir = os.path.dirname(__file__)
    kb_dir = os.path.join(base_dir, "knowledge_base")

    rag = SchoolCampusRAG(kb_dir=kb_dir)

    pdf_chunks = [c for c in rag.chunks if c["file_type"] == "pdf"]
    assert len(pdf_chunks) >= 2, "Expected at least 2 PDF sections"
    assert any(c["page"] == 1 for c in pdf_chunks), "PDF Page 1 missing"
    assert any(c["page"] == 2 for c in pdf_chunks), "PDF Page 2 missing"

    csv_chunks = [c for c in rag.chunks if c["file_type"] == "csv"]
    assert len(csv_chunks) >= 8, f"Expected 8+ CSV rows, got {len(csv_chunks)}"
    assert any("Tuition fee is INR" in c["text"] for c in csv_chunks), "CSV natural language serialization missing"
    print("[PASS] 2. PDF page number tracking and CSV natural language serialization passed.")


def test_metadata_filtering():
    base_dir = os.path.dirname(__file__)
    kb_dir = os.path.join(base_dir, "knowledge_base")

    rag = SchoolCampusRAG(kb_dir=kb_dir)

    # Filter by Finance/Admin
    finance_results = rag.retrieve("tuition payment due date", department="Finance/Admin", top_k=2)
    assert len(finance_results) > 0, "Should retrieve finance results"
    assert all(c["department"] == "Finance/Admin" for c in finance_results), "Non-finance chunk leaked through filter"

    # Filter by Health & Safety
    safety_results = rag.retrieve("evacuation assembly football ground", department="Health & Safety", top_k=2)
    assert len(safety_results) > 0, "Should retrieve safety results"
    assert all(c["department"] == "Health & Safety" for c in safety_results), "Non-safety chunk leaked through filter"
    print("[PASS] 3. Metadata pre-filtering (Department/Domain) passed.")


def test_query_generation_and_citations():
    base_dir = os.path.dirname(__file__)
    kb_dir = os.path.join(base_dir, "knowledge_base")

    rag = SchoolCampusRAG(kb_dir=kb_dir)

    res = rag.query("What is the late fee penalty for High School Term 1?", department="Finance/Admin", top_k=1)
    assert "question" in res, "Missing question key"
    assert "answer" in res and len(res["answer"]) > 10, "Empty answer returned"
    assert len(res["citations"]) == 1, "Expected 1 citation"
    assert res["citations"][0]["source"] == "fee_schedule_2024.csv", "Citation source mismatch"
    print("[PASS] 4. End-to-end query generation with exact citation attribution passed.")


if __name__ == "__main__":
    print("Running School Campus RAG Self-Checks...")
    test_multi_format_loading()
    test_pdf_page_tracking_and_csv_serialization()
    test_metadata_filtering()
    test_query_generation_and_citations()
    print("\n>>> All 4 School Campus RAG self-checks passed successfully! <<<")
