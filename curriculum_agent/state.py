"""Shared LangGraph state and small helpers for evidence handling."""
from __future__ import annotations

import operator
import re
from typing import Annotated, Dict, List, Optional, TypedDict

from .retrieval import tokenize


class CurriculumState(TypedDict, total=False):
    profile: Dict                       # LearnerProfile as dict
    analysis: Dict                      # ProfileAnalysis
    queries: Dict[str, str]             # topic -> search query
    evidence: Dict[str, List[Dict]]     # topic -> retrieved chunks
    evidence_scores: Dict[str, float]   # topic -> best rerank score
    weak_topics: List[str]              # topics whose evidence was insufficient
    retrieval_attempts: int
    curriculum: Dict
    explanations: List[Dict]
    assignments: List[Dict]
    assessment: List[Dict]
    review: Dict
    revision_count: int
    feedback: str
    trace: Annotated[List[Dict], operator.add]   # appended to by every node


def similarity(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def best_match(name: str, candidates: List[str], minimum: float = 0.0) -> Optional[str]:
    scored = sorted(((similarity(name, c), c) for c in candidates), reverse=True)
    if scored and scored[0][0] > minimum:
        return scored[0][1]
    return None


def number_evidence(evidence: Dict[str, List[Dict]]) -> Dict[str, Dict]:
    """Give every unique chunk a stable short id (S1, S2, ...) used for citations."""
    catalog: Dict[str, Dict] = {}
    seen: Dict[str, str] = {}
    for topic in sorted(evidence):
        for chunk in evidence[topic]:
            cid = chunk["chunk_id"]
            if cid not in seen:
                seen[cid] = f"S{len(seen) + 1}"
                catalog[seen[cid]] = {**chunk, "id": seen[cid]}
    return catalog


def ids_for_topic(evidence: Dict[str, List[Dict]], catalog: Dict[str, Dict], topic: str) -> List[str]:
    key = topic if topic in evidence else best_match(topic, list(evidence))
    if key is None:
        return []
    by_chunk = {c["chunk_id"]: sid for sid, c in catalog.items()}
    return [by_chunk[c["chunk_id"]] for c in evidence[key] if c["chunk_id"] in by_chunk]  # rerank order


def format_evidence(catalog: Dict[str, Dict], ids: Optional[List[str]] = None, max_chars: int = 700) -> str:
    rows = []
    for sid, chunk in catalog.items():
        if ids is not None and sid not in ids:
            continue
        text = re.sub(r"\s+", " ", chunk["text"])[:max_chars]
        rows.append(f"[{sid}] ({chunk['source']}) {text}")
    return "\n".join(rows) or "(no evidence retrieved)"
