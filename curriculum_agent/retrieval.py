"""Hybrid retrieval: BM25 (keyword) + FAISS (semantic) fused with Reciprocal Rank
Fusion, then re-ordered by a cross-encoder reranker.

                 +--> BM25 top-n ---+
    query -------|                  |--> weighted RRF --> cross-encoder --> top-k
                 +--> FAISS top-n --+
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from .config import Settings, get_settings
from .ingestion import load_directory, split_documents

log = logging.getLogger(__name__)

STOPWORDS = set(
    "a an the and or of to in on for with is are was were be been by as at from that this it its how what why "
    "when which who into about over under than then so do does did can could should would explain introduction".split()
)


def tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


# ---------------------------------------------------------------- embeddings
def get_embeddings(settings: Optional[Settings] = None) -> tuple[Embeddings, str]:
    s = settings or get_settings()
    if s.embedding_provider != "fake":
        try:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            emb = HuggingFaceEmbeddings(model_name=s.embedding_model, encode_kwargs={"normalize_embeddings": True})
            emb.embed_query("warm up")
            return emb, s.embedding_model
        except Exception as exc:
            log.warning("HuggingFace embeddings unavailable (%s); using hashed fake embeddings.", exc)
    return DeterministicFakeEmbedding(size=384), "deterministic-fake (BM25 carries relevance)"


# ---------------------------------------------------------------- rerankers
class LexicalReranker:
    """Fallback reranker: share of distinct query terms found in the chunk (coverage),
    plus a small bonus for how often they occur (density)."""

    name = "lexical-overlap"

    def score(self, query: str, docs: Sequence[Document]) -> List[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(docs)
        out = []
        for d in docs:
            tokens = tokenize(d.page_content)
            coverage = len(q & set(tokens)) / len(q)
            density = min(1.0, sum(t in q for t in tokens) / (3 * len(q)))
            out.append(0.8 * coverage + 0.2 * density)
        return out


class CrossEncoderReranker:
    """ms-marco cross-encoder: reads (query, chunk) together, far more precise than bi-encoders."""

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)
        self.name = model_name

    def score(self, query: str, docs: Sequence[Document]) -> List[float]:
        if not docs:
            return []
        logits = self.model.predict([(query, d.page_content) for d in docs])
        return [1 / (1 + math.exp(-float(x))) for x in logits]  # sigmoid -> 0..1


def get_reranker(settings: Optional[Settings] = None):
    s = settings or get_settings()
    if s.reranker == "cross-encoder":
        try:
            return CrossEncoderReranker(s.reranker_model)
        except Exception as exc:
            log.warning("Cross-encoder unavailable (%s); using lexical reranker.", exc)
    return LexicalReranker()


# ---------------------------------------------------------------- knowledge base
@dataclass
class RetrievedChunk:
    doc: Document
    bm25_rank: Optional[int]
    vector_rank: Optional[int]
    rrf_score: float
    rerank_score: float

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.doc.metadata.get("chunk_id"),
            "source": self.doc.metadata.get("source"),
            "page": self.doc.metadata.get("page"),
            "text": self.doc.page_content,
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "rrf_score": round(self.rrf_score, 4),
            "rerank_score": round(self.rerank_score, 3),
        }


class KnowledgeBase:
    def __init__(self, chunks: List[Document], vectorstore: FAISS, settings: Settings, embedding_name: str):
        self.settings = settings
        self.chunks = chunks
        self.vectorstore = vectorstore
        self.embedding_name = embedding_name
        self.bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
        self.bm25.k = settings.candidates_per_retriever
        self.reranker = get_reranker(settings)

    # -------- construction
    @classmethod
    def from_documents(cls, docs: List[Document], settings: Optional[Settings] = None) -> "KnowledgeBase":
        s = settings or get_settings()
        chunks = split_documents(docs, s)
        if not chunks:
            raise ValueError("No text could be extracted from the provided documents.")
        embeddings, name = get_embeddings(s)
        return cls(chunks, FAISS.from_documents(chunks, embeddings), s, name)

    @classmethod
    def from_directory(cls, directory: Path, settings: Optional[Settings] = None, use_cache: bool = True) -> "KnowledgeBase":
        """Build (or load a cached) index for every supported file in `directory`."""
        s = settings or get_settings()
        directory = Path(directory)
        fingerprint = _fingerprint(directory, s)
        cache = s.index_dir / fingerprint
        embeddings, name = get_embeddings(s)
        if use_cache and (cache / "index.faiss").exists():
            vs = FAISS.load_local(str(cache), embeddings, allow_dangerous_deserialization=True)
            chunks = list(vs.docstore._dict.values())  # type: ignore[attr-defined]
            log.info("Loaded cached index %s (%d chunks)", fingerprint, len(chunks))
            return cls(chunks, vs, s, name)
        chunks = split_documents(load_directory(directory), s)
        if not chunks:
            raise ValueError(f"No supported documents found in {directory}")
        vs = FAISS.from_documents(chunks, embeddings)
        if use_cache:
            cache.mkdir(parents=True, exist_ok=True)
            vs.save_local(str(cache))
        return cls(chunks, vs, s, name)

    def stats(self) -> Dict:
        return {
            "chunks": len(self.chunks),
            "sources": sorted({c.metadata.get("source") for c in self.chunks}),
            "embeddings": self.embedding_name,
            "reranker": self.reranker.name,
        }

    # -------- search
    def search(self, query: str, k: Optional[int] = None) -> List[RetrievedChunk]:
        s = self.settings
        k = k or s.top_k
        n = s.candidates_per_retriever
        bm25_hits = self.bm25.invoke(query)[:n]
        vector_hits = self.vectorstore.similarity_search(query, k=n)

        # Weighted Reciprocal Rank Fusion (k=60 is the standard constant).
        fused: Dict[str, Dict] = {}
        for weight, hits, key in ((s.bm25_weight, bm25_hits, "bm25"), (1 - s.bm25_weight, vector_hits, "vector")):
            for rank, doc in enumerate(hits, start=1):
                cid = doc.metadata.get("chunk_id") or doc.page_content[:50]
                entry = fused.setdefault(cid, {"doc": doc, "bm25": None, "vector": None, "rrf": 0.0})
                entry[key] = rank
                entry["rrf"] += weight / (60 + rank)

        candidates = sorted(fused.values(), key=lambda e: e["rrf"], reverse=True)[: 2 * n]
        scores = self.reranker.score(query, [c["doc"] for c in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:k]
        return [RetrievedChunk(c["doc"], c["bm25"], c["vector"], c["rrf"], sc) for c, sc in ranked]


def _fingerprint(directory: Path, s: Settings) -> str:
    h = hashlib.md5()
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.name}{st.st_size}{st.st_mtime}".encode())
    h.update(json.dumps([s.embedding_provider, s.embedding_model, s.chunk_size, s.chunk_overlap]).encode())
    return h.hexdigest()[:12]
