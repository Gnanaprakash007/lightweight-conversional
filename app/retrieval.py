from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    chunk_id: str
    source: str
    section: str
    doc_type: str
    service_type: str
    content: str


class MarkdownProcessor:
    HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")

    def _infer_doc_type(self, text: str) -> str:
        t = text.lower()
        if "atm" in t or "branch" in t:
            return "location"
        if "support" in t or "help" in t:
            return "support"
        if "kyc" in t or "account" in t or "procedure" in t:
            return "procedure"
        return "service"

    def _infer_service_type(self, text: str) -> str:
        t = text.lower()
        if "loan" in t:
            return "loan"
        if "card" in t:
            return "card"
        if "transfer" in t or "payment" in t:
            return "payments"
        if "savings" in t or "deposit" in t:
            return "deposits"
        return "general"

    def parse_markdown(self, path: Path) -> list[Chunk]:
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        chunks: list[Chunk] = []
        current_section = "Introduction"
        buffer: list[str] = []
        chunk_index = 0

        def flush() -> None:
            nonlocal chunk_index
            content = "\n".join(buffer).strip()
            if not content:
                return
            chunks.append(
                Chunk(
                    chunk_id=f"{path.stem}-{chunk_index}",
                    source=path.name,
                    section=current_section,
                    doc_type=self._infer_doc_type(content),
                    service_type=self._infer_service_type(content),
                    content=content,
                )
            )
            chunk_index += 1

        for line in lines:
            heading = self.HEADING_PATTERN.match(line.strip())
            if heading:
                flush()
                buffer = []
                current_section = heading.group(2).strip()
                continue
            buffer.append(line)
        flush()
        return chunks


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.corpus = [c.content for c in chunks]
        self.tokenized = [self._tokenize(t) for t in self.corpus]
        self.bm25 = BM25Okapi(self.tokenized)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        lo = np.min(scores)
        hi = np.max(scores)
        if hi - lo < 1e-9:
            return np.zeros_like(scores)
        return (scores - lo) / (hi - lo)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        q_tokens = self._tokenize(query)
        bm25_scores = np.array(self.bm25.get_scores(q_tokens), dtype=float)
        q_vec = self.vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        bm25_norm = self._normalize(bm25_scores)
        tfidf_norm = self._normalize(np.array(tfidf_scores, dtype=float))
        hybrid = 0.55 * tfidf_norm + 0.45 * bm25_norm
        top_idx = np.argsort(hybrid)[::-1][:top_k]
        return [(self.chunks[i], float(hybrid[i])) for i in top_idx]


class RetrievalStore:
    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.retriever: HybridRetriever | None = None

    def build_from_docs(self, docs_dir: Path) -> int:
        processor = MarkdownProcessor()
        chunks: list[Chunk] = []
        for md_path in sorted(docs_dir.glob("*.md")):
            chunks.extend(processor.parse_markdown(md_path))
        docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [c.__dict__ for c in chunks],
        }
        self.index_path.write_bytes(pickle.dumps(payload))
        self.retriever = HybridRetriever(chunks)
        return len(chunks)

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index not found at {self.index_path}. Build it first.")
        payload = pickle.loads(self.index_path.read_bytes())
        chunks = [Chunk(**item) for item in payload["chunks"]]
        self.retriever = HybridRetriever(chunks)

    def ensure_loaded(self, docs_dir: Path) -> None:
        if self.retriever is not None:
            return
        if self.index_path.exists():
            self.load()
            return
        self.build_from_docs(docs_dir)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        if self.retriever is None:
            raise RuntimeError("Retriever not initialized")
        return self.retriever.search(query, top_k=top_k)


def serialize_retrieval_results(results: list[tuple[Chunk, float]]) -> list[dict]:
    out: list[dict] = []
    for chunk, score in results:
        out.append(
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "section": chunk.section,
                "doc_type": chunk.doc_type,
                "service_type": chunk.service_type,
                "score": round(score, 4),
                "preview": chunk.content[:140],
            }
        )
    return out

