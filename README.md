# Greenfield Academy: School & Campus Operations RAG Assistant

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Multi-Format](https://img.shields.io/badge/Formats-PDF%20%7C%20CSV%20%7C%20MD%20%7C%20TXT-purple.svg)]()
[![LM Studio](https://img.shields.io/badge/Local%20LLM-LM%20Studio-green.svg)](https://lmstudio.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade **Multi-Format Retrieval-Augmented Generation (RAG)** system designed for school campuses, universities, and educational institutions.

Unlike basic toy RAG pipelines that only process single `.txt` files, this system ingests **real-world school documents across four diverse formats** (**PDF campus manuals**, **tabular CSV fee schedules**, **Markdown handbooks**, and **plain-text academic policies**), combines vector similarity with **metadata pre-filtering** (Department and Grade Level), and returns **source-attributed answers with exact page and table citations**.

---

## System Architecture

```
                       ┌──────────────────────────────────────────────┐
                       │  Multi-Format Knowledge Base Documents       │
                       │  • PDF: Campus Safety Manual (Multi-Page)    │
                       │  • CSV: 2024 Fee Schedule (Tabular Data)     │
                       │  • MD:  Student Handbook (Section Headers)   │
                       │  • TXT: Grading & Retest Policies            │
                       └──────────────────────┬───────────────────────┘
                                              │
                                              ▼
                       ┌──────────────────────────────────────────────┐
                       │   Multi-Format Document Loader & Parser      │
                       │   • PDF Page-Number Tracking                 │
                       │   • CSV Natural Language Row Serialization   │
                       │   • Markdown / Text Section Segmentation     │
                       └──────────────────────┬───────────────────────┘
                                              │
                                              ▼
                       ┌──────────────────────────────────────────────┐
                       │   Metadata Enrichment Engine                 │
                       │   Tags: {department, grade_level, page, file}│
                       └──────────────────────┬───────────────────────┘
                                              │
                                              ▼
                       ┌──────────────────────────────────────────────┐
                       │   Vector Ingestion (LM Studio /v1/embeddings)│
                       │   L2-Normalized Embedding Matrix (NumPy)     │
                       └──────────────────────┬───────────────────────┘
                                              │
    User Query + Filters                      ▼
    (e.g., Dept="Finance")   ┌────────────────────────────────────────┐
              └─────────────►│ Metadata Pre-Filter + Cosine Similarity│
                             └────────────────┬───────────────────────┘
                                              │ Top-K Chunks + Metadata
                                              ▼
                             ┌────────────────────────────────────────┐
                             │ Grounded Prompt Formulation            │
                             │ (Context + Strict Policy Instructions) │
                             └────────────────┬───────────────────────┘
                                              │
                                              ▼
                             ┌────────────────────────────────────────┐
                             │ Local LLM Inference (LM Studio /v1)    │
                             └────────────────┬───────────────────────┘
                                              │
                                              ▼
                             ┌────────────────────────────────────────┐
                             │ Official Answer + Exact Page Citations │
                             └────────────────────────────────────────┘
```

---

## Key Engineering Highlights

### 1. Tabular CSV Serialization for Embeddings
* **Problem:** Dense embedding models perform poorly on raw comma-separated CSV rows because they lack sentence context.
* **Solution:** The loader converts structured CSV rows into natural language passages:
  ```text
  "Official Fee Schedule for High School (Grades 9-10) (Term 1): 
   Tuition fee is INR 44000, laboratory & library fee is INR 7500, 
   total payable amount is INR 51500. Payment due date is 15th June 2024. 
   Late payment penalty is INR 1000 after 10 days."
  ```
  This allows vector similarity search to accurately match queries like *"How much is the term fee for class 10?"* with cosine similarity > 0.83.

### 2. PDF Page-Level Attribution
* Chunks extracted from PDF manuals preserve exact **page numbers** (`Page 1`, `Page 2`).
* When an answer is synthesized, the system outputs citations pointing directly to the manual page:
  `[PDF] campus_safety_and_health.pdf (Page 1) > 1. Emergency Evacuation Standards`.

### 3. Metadata Pre-Filtering (Predicate Pushdown)
* Users can query with specific filters (Department: `Finance/Admin`, `Academics`, `Health & Safety`, `Student Welfare`; Grade Level: `Primary`, `Middle`, `High School`).
* Metadata pre-filtering restricts vector distance calculations to relevant candidate slices, preventing context pollution and speeding up retrieval.

### 4. Zero Hallucinations Guardrail
* A strict prompt instruction enforces that if a policy is not explicitly documented, the system replies:
  `"I cannot find this information in the official school documentation."`

---

## Project Structure

```
school-campus-rag/
├── README.md                   # Architecture, setup, and interview talking points
├── requirements.txt            # Python dependencies (pypdf, requests, numpy, reportlab)
├── .gitignore
├── main.py                     # Interactive CLI with metadata filter commands
├── test_school_rag.py          # Standalone assertion-based test suite
├── knowledge_base/             # Multi-format official documents
│   ├── campus_safety_and_health.pdf  (PDF Safety Manual with Page Tracking)
│   ├── fee_schedule_2024.csv         (CSV Tabular Fee Structure)
│   ├── student_handbook.md           (Markdown Code of Conduct & Attendance)
│   └── grading_and_exam_policy.txt   (Text GPA, Promotion & Retest Rules)
└── src/
    ├── __init__.py
    ├── document_loader.py      # Multi-format parser with metadata tagging
    └── rag_engine.py           # Retrieval, cosine ranking, and LM Studio LLM interface
```

---

## Quickstart Guide

### 1. Prerequisites
Ensure **LM Studio** is running with its local server toggled **ON** at `http://localhost:1234` with an embedding model (`nomic-embed-text-v1.5`) and a chat model (e.g., `Gemma 2/4`, `Qwen 2.5/3.5`, or `Llama 3`).

### 2. Installation
```bash
git clone https://github.com/utkarsh-alone/school-campus-rag.git
cd school-campus-rag
pip install -r requirements.txt
```

### 3. Run Self-Checks
Run the automated test suite verifying multi-format loading, PDF page tracking, metadata filtering, and generation:
```bash
python test_school_rag.py
```
Expected output:
```text
Running School Campus RAG Self-Checks...
[PASS] 1. Multi-format ingestion passed (Formats: {'markdown', 'pdf', 'text', 'csv'}).
[PASS] 2. PDF page number tracking and CSV natural language serialization passed.
[PASS] 3. Metadata pre-filtering (Department/Domain) passed.
[PASS] 4. End-to-end query generation with exact citation attribution passed.

>>> All 4 School Campus RAG self-checks passed successfully! <<<
```

### 4. Run the Interactive Assistant
```bash
python main.py
```

### 5. Interactive Commands & Sample Questions

#### Direct Questions:
* **PDF Query:** `What is the fire drill evacuation time and where is the assembly area?`
  *(Returns 3 minutes and football ground, citing `campus_safety_and_health.pdf (Page 1)`)*
* **CSV Query:** `What is the total payable fee for High School Grades 9-10 Term 1?`
  *(Returns INR 51,500, citing `fee_schedule_2024.csv`)*
* **Text Policy:** `What aggregate score is required to be eligible for supplementary retest?`
  *(Returns 40% to 49%, citing `grading_and_exam_policy.txt`)*
* **Markdown Query:** `What are the rules regarding mobile phones for Middle School students?`
  *(Returns locked in lockers 8:00 AM to 3:30 PM, citing `student_handbook.md`)*

#### Metadata Filter Commands:
* Filter by Department: `/dept Finance` then ask `When is the fee due?`
* Filter by Grade Level: `/grade High School`
* Reset Filters: `/reset`

#### One-Line Command-Line Query:
```bash
python main.py --dept Finance "What is the late fee penalty for Grade 11 Science?"
```

---

## How to Put This on Your Resume & Talk About It

### Resume Bullet Point:
> **School & Campus Operations Multi-Format RAG Platform** | *Python, LM Studio, NumPy, PyPDF, Pandas*
> * Architected an end-to-end RAG system ingesting multi-format school documentation (PDF manuals, CSV fee tables, Markdown handbooks, and policy texts).
> * Implemented metadata pre-filtering (Department, Grade Level) and natural language tabular serialization to ensure high-precision semantic retrieval (>0.83 similarity).
> * Engineered exact source-attribution citations (document, section, and PDF page numbers) with strict grounding guardrails to eliminate policy hallucinations.

### Top Interview Talking Points:
1. **Handling Tabular Data in RAG:**
   *"Instead of passing raw CSV tables to vector embeddings, I built a tabular serialization layer that converts structured rows into natural language sentences with column headers. This allows dense embeddings to capture the relationship between Grade, Term, and Tuition fee."*
2. **Metadata Filtering vs. Post-Filtering:**
   *"I implemented metadata pre-filtering (predicate pushdown) so that queries with department or grade tags restrict the vector search space before cosine distance computation, cutting search latency and eliminating irrelevant cross-department context."*
