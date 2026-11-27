"""Multi-format school document loader for Markdown, Text, CSV, and PDF files.

Extracts text into structured chunks with rich metadata tags (department, grade_level, page/section).
"""

import os
import re
import csv
import glob
from typing import List, Dict, Any
import pypdf


class SchoolDocumentLoader:
    """Loads and standardizes school documents across PDF, CSV, Markdown, and Text."""

    def __init__(self, kb_dir: str):
        self.kb_dir = kb_dir

    def load_all(self) -> List[Dict[str, Any]]:
        chunks = []
        for fpath in glob.glob(os.path.join(self.kb_dir, "*.*")):
            ext = os.path.splitext(fpath)[1].lower()
            if ext == ".md":
                chunks.extend(self._load_markdown(fpath))
            elif ext == ".csv":
                chunks.extend(self._load_csv(fpath))
            elif ext == ".txt":
                chunks.extend(self._load_text(fpath))
            elif ext == ".pdf":
                chunks.extend(self._load_pdf(fpath))
        return chunks

    def _infer_department(self, text: str, fname: str) -> str:
        lower = (text + " " + fname).lower()
        if "fee" in lower or "tuition" in lower or "penalty" in lower or "payable" in lower:
            return "Finance/Admin"
        elif "exam" in lower or "grading" in lower or "gpa" in lower or "scholarship" in lower:
            return "Academics"
        elif "safety" in lower or "fire" in lower or "nurse" in lower or "infirmary" in lower:
            return "Health & Safety"
        elif "attendance" in lower or "device" in lower or "discipline" in lower or "handbook" in lower:
            return "Student Welfare"
        return "General"

    def _infer_grade_level(self, text: str) -> str:
        lower = text.lower()
        if "high school" in lower or "grades 9" in lower or "grades 11" in lower or "grades 12" in lower:
            return "High School (9-12)"
        elif "middle school" in lower or "grades 6" in lower or "grades 8" in lower:
            return "Middle School (6-8)"
        elif "primary" in lower or "grades 1" in lower or "grades 5" in lower:
            return "Primary (1-5)"
        return "All"

    def _load_markdown(self, fpath: str) -> List[Dict[str, Any]]:
        fname = os.path.basename(fpath)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()

        sections = re.split(r"\n(?=##?\s)", content)
        chunks = []
        for idx, sec in enumerate(sections):
            sec_text = sec.strip()
            if len(sec_text) < 20:
                continue
            lines = sec_text.splitlines()
            title = lines[0].replace("#", "").strip() if lines[0].startswith("#") else f"Section {idx+1}"
            chunks.append({
                "chunk_id": f"{fname}::sec_{idx+1}",
                "source": fname,
                "file_type": "markdown",
                "section_title": title,
                "department": self._infer_department(sec_text, fname),
                "grade_level": self._infer_grade_level(sec_text),
                "page": None,
                "text": sec_text,
            })
        return chunks

    def _load_text(self, fpath: str) -> List[Dict[str, Any]]:
        fname = os.path.basename(fpath)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read()

        # Split on numbered sections (e.g. 1. GRADING SCALE)
        sections = re.split(r"\n(?=\d+\.\s+[A-Z])", content)
        chunks = []
        for idx, sec in enumerate(sections):
            sec_text = sec.strip()
            if len(sec_text) < 20:
                continue
            lines = sec_text.splitlines()
            title = lines[0].strip() if lines else f"Section {idx+1}"
            chunks.append({
                "chunk_id": f"{fname}::sec_{idx+1}",
                "source": fname,
                "file_type": "text",
                "section_title": title,
                "department": self._infer_department(sec_text, fname),
                "grade_level": self._infer_grade_level(sec_text),
                "page": None,
                "text": sec_text,
            })
        return chunks

    def _load_csv(self, fpath: str) -> List[Dict[str, Any]]:
        """Converts tabular CSV fee rows into natural language searchable passages."""
        fname = os.path.basename(fpath)
        chunks = []
        with open(fpath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_idx, row in enumerate(reader, start=1):
                grade = row.get("Grade_Level", "General")
                term = row.get("Term", "Annual")
                tuition = row.get("Tuition_Fee_INR", "0")
                lab = row.get("Lab_Library_Fee_INR", "0")
                total = row.get("Total_Payable_INR", "0")
                due = row.get("Due_Date", "N/A")
                late = row.get("Late_Fee_Penalty_INR", "N/A")

                # Natural language serialization for vector embeddings
                row_text = (
                    f"Official Fee Schedule for {grade} ({term}): "
                    f"Tuition fee is INR {tuition}, laboratory & library fee is INR {lab}, "
                    f"total payable amount is INR {total}. "
                    f"Payment due date is {due}. Late payment penalty is INR {late}."
                )

                chunks.append({
                    "chunk_id": f"{fname}::row_{row_idx}",
                    "source": fname,
                    "file_type": "csv",
                    "section_title": f"Fee Schedule: {grade} ({term})",
                    "department": "Finance/Admin",
                    "grade_level": self._infer_grade_level(grade),
                    "page": None,
                    "text": row_text,
                })
        return chunks

    def _load_pdf(self, fpath: str) -> List[Dict[str, Any]]:
        fname = os.path.basename(fpath)
        chunks = []
        reader = pypdf.PdfReader(fpath)

        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            # Split page text into numbered sub-sections if present
            sections = re.split(r"\n(?=\d+\.\s+)", raw_text)
            for s_idx, sec in enumerate(sections):
                sec_text = sec.strip()
                if len(sec_text) < 25:
                    continue
                first_line = sec_text.splitlines()[0].strip()
                chunks.append({
                    "chunk_id": f"{fname}::p{page_idx}_s{s_idx+1}",
                    "source": fname,
                    "file_type": "pdf",
                    "section_title": first_line,
                    "department": self._infer_department(sec_text, fname),
                    "grade_level": self._infer_grade_level(sec_text),
                    "page": page_idx,
                    "text": sec_text,
                })
        return chunks
