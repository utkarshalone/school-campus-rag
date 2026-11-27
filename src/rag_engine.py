"""Campus RAG Engine with metadata-filtered retrieval and automated citations."""

import os
import re
from typing import List, Dict, Any, Optional
import requests
import numpy as np

from src.document_loader import SchoolDocumentLoader


class SchoolCampusRAG:
    """School Operations & Policy RAG Engine with metadata filtering and citation attribution."""

    def __init__(
        self,
        kb_dir: str,
        base_url: str = "http://127.0.0.1:1234/v1",
        embedding_model: Optional[str] = None,
        chat_model: Optional[str] = None,
    ):
        self.kb_dir = kb_dir
        self.base_url = base_url.rstrip("/")
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, 0))

        self._auto_detect_models()
        self.index()

    def _auto_detect_models(self) -> None:
        """Auto-discovers running models from LM Studio /v1/models."""
        try:
            resp = requests.get(f"{self.base_url}/models", timeout=3)
            if resp.status_code == 200:
                models = [m["id"] for m in resp.json().get("data", [])]

                if not self.embedding_model:
                    embeds = [m for m in models if "embed" in m.lower()]
                    self.embedding_model = embeds[0] if embeds else "text-embedding-nomic-embed-text-v1.5"

                if not self.chat_model:
                    fast_models = [
                        "google/gemma-4-12b-qat",
                        "gemma4-latest",
                        "qwen/qwen3.5-9b",
                        "qwen3.5-9b-claude-4.6-opus-reasoning-distilled-v2",
                    ]
                    for candidate in fast_models:
                        if candidate in models:
                            self.chat_model = candidate
                            break
                    if not self.chat_model:
                        chat_candidates = [m for m in models if "embed" not in m.lower()]
                        self.chat_model = chat_candidates[0] if chat_candidates else "local-model"
        except Exception:
            self.embedding_model = self.embedding_model or "text-embedding-nomic-embed-text-v1.5"
            self.chat_model = self.chat_model or "google/gemma-4-12b-qat"

    def _embed_text(self, text: str) -> np.ndarray:
        """Fetches vector embedding for text from LM Studio or fallback."""
        try:
            payload = {"model": self.embedding_model, "input": text}
            resp = requests.post(f"{self.base_url}/embeddings", json=payload, timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                vec = np.array(data["data"][0]["embedding"], dtype=np.float32)
                norm = np.linalg.norm(vec)
                return vec / norm if norm > 0 else vec
        except Exception:
            pass

        # Fallback deterministic vector
        dim = 128
        vec = np.zeros(dim, dtype=np.float32)
        words = re.findall(r"\b\w{3,}\b", text.lower())
        for w in words:
            vec[hash(w) % dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def index(self) -> int:
        """Loads all documents across formats and indexes embeddings."""
        loader = SchoolDocumentLoader(self.kb_dir)
        self.chunks = loader.load_all()
        if not self.chunks:
            return 0

        vec_list = [self._embed_text(c["text"]) for c in self.chunks]
        self.embeddings = np.array(vec_list, dtype=np.float32)
        return len(self.chunks)

    def retrieve(
        self,
        query: str,
        department: Optional[str] = None,
        grade_level: Optional[str] = None,
        file_type: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Retrieves top-K chunks with metadata pre-filtering."""
        if len(self.chunks) == 0 or len(self.embeddings) == 0:
            return []

        # Step 1: Metadata Pre-Filtering
        candidate_indices = []
        for idx, chunk in enumerate(self.chunks):
            if department and department.lower() not in chunk.get("department", "").lower():
                continue
            if grade_level and grade_level.lower() not in chunk.get("grade_level", "").lower() and chunk.get("grade_level") != "All":
                continue
            if file_type and file_type.lower() != chunk.get("file_type", "").lower():
                continue
            candidate_indices.append(idx)

        # Fallback to all chunks if filters prune entire candidate pool
        if not candidate_indices:
            candidate_indices = list(range(len(self.chunks)))

        # Step 2: Vector Similarity Ranking
        q_vec = self._embed_text(query)
        candidate_embeddings = self.embeddings[candidate_indices]
        sims = np.dot(candidate_embeddings, q_vec)

        ranked_order = np.argsort(sims)[::-1][:top_k]

        results = []
        for r_idx in ranked_order:
            actual_chunk_idx = candidate_indices[r_idx]
            item = dict(self.chunks[actual_chunk_idx])
            item["similarity_score"] = round(float(sims[r_idx]), 4)
            results.append(item)

        return results

    def query(
        self,
        user_question: str,
        department: Optional[str] = None,
        grade_level: Optional[str] = None,
        file_type: Optional[str] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """End-to-End RAG: Filtered Retrieval -> Citation Prompt -> LM Studio Generation."""
        retrieved_chunks = self.retrieve(
            query=user_question,
            department=department,
            grade_level=grade_level,
            file_type=file_type,
            top_k=top_k,
        )

        # Build citation context blocks
        context_blocks = []
        for idx, c in enumerate(retrieved_chunks, 1):
            page_info = f", Page {c['page']}" if c.get("page") else ""
            header = f"[Source {idx}: {c['source']} ({c['file_type'].upper()}{page_info}) | Dept: {c['department']} | Grade: {c['grade_level']}]"
            context_blocks.append(f"{header}\n{c['text']}")

        full_context = "\n\n".join(context_blocks)

        system_prompt = (
            "You are Greenfield Academy's official AI Campus Assistant. "
            "Answer the user's inquiry accurately using ONLY the provided official school context. "
            "If the information is not present in the context, explicitly state: "
            "'I cannot find this information in the official school documentation.' "
            "Always be clear, factual, and mention relevant rules, deadlines, or fees when present."
        )

        user_content = f"Official School Context:\n{full_context}\n\nUser Question: {user_question}\n\nOfficial Answer:"

        payload = {
            "model": self.chat_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.1,
            "max_tokens": 800,
        }

        answer = ""
        try:
            resp = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=30)
            if resp.status_code == 200:
                choice = resp.json()["choices"][0]["message"]
                content = (choice.get("content") or "").strip()
                reasoning = (choice.get("reasoning_content") or "").strip()
                answer = content if content else reasoning
            else:
                answer = f"Error from LM Studio (HTTP {resp.status_code}): {resp.text}"
        except Exception as e:
            answer = f"Could not connect to LM Studio at {self.base_url}: {e}"

        citations = []
        for c in retrieved_chunks:
            page_str = f"Page {c['page']}" if c.get("page") else "Section"
            citations.append({
                "source": c["source"],
                "file_type": c["file_type"],
                "reference": f"{c['source']} ({page_str}) > {c['section_title']}",
                "department": c["department"],
                "grade_level": c["grade_level"],
                "similarity": c["similarity_score"],
            })

        return {
            "question": user_question,
            "answer": answer,
            "applied_filters": {
                "department": department or "All",
                "grade_level": grade_level or "All",
                "file_type": file_type or "All",
            },
            "citations": citations,
        }
