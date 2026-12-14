"""Dynamic selection of topics needing extra learner attention from diagnosis data."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .schemas import LearnerProfile
from .state import similarity

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
BELOW_MASTERY_THRESHOLD = 50.0


def _clamp_mastery(value: Any) -> float:
    """Convert a mastery value to a finite float clamped to [0.0, 100.0]."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return round(max(0.0, min(100.0, num)), 1)


def _normalize_priority(value: Any) -> str:
    p = str(value or "").strip().lower()
    return p if p in PRIORITY_ORDER else "low"


def select_attention_topics(
    skill_gaps: Optional[Sequence[Dict[str, Any]]],
    limit: int = 3,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Select up to `limit` topics needing the most attention from `analysis['skill_gaps']`.

    Selection rules:
    1. Prioritise topics marked 'high'.
    2. Within the same priority level, sort by ascending mastery score.
    3. Include topics with mastery < 50% even when priority is 'medium' or 'low'.
    4. Return at most `limit` (default 3) topics.
    5. If no topic is flagged (no 'high' priority and no mastery < 50%), return the
       lowest-mastery topics as areas to monitor without relabelling them as 'high'.
    6. Handle missing/empty/malformed skill-gap entries gracefully.
    7. Clamp mastery scores to [0.0, 100.0].

    Returns `(topics, is_monitor_mode)`.
    """
    if not skill_gaps or limit <= 0:
        return [], False

    cleaned: List[Dict[str, Any]] = []
    for raw in skill_gaps:
        if not isinstance(raw, dict):
            continue
        topic = str(raw.get("topic") or "").strip()
        if not topic:
            continue
        mastery = _clamp_mastery(raw.get("mastery"))
        priority = _normalize_priority(raw.get("priority"))
        reason = str(raw.get("reason") or "").strip()
        if not reason:
            reason = f"Estimated mastery is {mastery:.0f}% ({priority} priority)."
        flagged = priority == "high" or mastery < BELOW_MASTERY_THRESHOLD
        cleaned.append(
            {
                "topic": topic,
                "mastery": mastery,
                "priority": priority,
                "reason": reason,
                "flagged": flagged,
            }
        )

    if not cleaned:
        return [], False

    flagged_items = [item for item in cleaned if item["flagged"]]
    if not flagged_items:
        # No topic is flagged: show the lowest-mastery topics as areas to monitor,
        # preserving their real priority rather than labelling them high priority.
        monitored = sorted(
            cleaned,
            key=lambda item: (item["mastery"], PRIORITY_ORDER[item["priority"]], item["topic"].lower()),
        )[:limit]
        return monitored, True

    # Sort flagged items: 'high' first, then (< 50% mastery) medium/low by priority & ascending mastery.
    flagged_items.sort(
        key=lambda item: (PRIORITY_ORDER[item["priority"]], item["mastery"], item["topic"].lower())
    )
    selected = list(flagged_items[:limit])

    if len(selected) < limit:
        selected_topics = {item["topic"].lower() for item in selected}
        remaining = [item for item in cleaned if item["topic"].lower() not in selected_topics]
        remaining.sort(
            key=lambda item: (PRIORITY_ORDER[item["priority"]], item["mastery"], item["topic"].lower())
        )
        selected.extend(remaining[: limit - len(selected)])

    return selected, False


def preview_attention_from_quiz(
    updated_profile: LearnerProfile,
    quiz_topic_scores: Optional[Dict[str, float]],
    previous_gaps: Optional[Sequence[Dict[str, Any]]] = None,
    limit: int = 3,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Build an immediate post-quiz preview of topics needing attention before full plan regeneration."""
    quiz_scores_map = quiz_topic_scores or {}
    known_lower = [t.lower() for t in updated_profile.known_topics]
    candidates: List[Dict[str, Any]] = []

    def _find_quiz_score(topic_name: str) -> Optional[float]:
        for qt, qs in quiz_scores_map.items():
            if similarity(qt, topic_name) > 0.5:
                return _clamp_mastery(qs)
        return None

    for topic, score in updated_profile.quiz_scores.items():
        mastery = _clamp_mastery(score)
        is_known = any(similarity(topic, k) > 0.5 for k in known_lower)
        if mastery >= 80.0 and is_known:
            continue
        q_score = _find_quiz_score(topic)
        priority = "high" if mastery < 40.0 else "medium" if mastery < 70.0 else "low"
        if q_score is not None:
            reason = f"Quiz score {q_score:.0f}% · updated mastery {mastery:.0f}%"
        else:
            reason = f"Current mastery {mastery:.0f}% in learner profile"
        candidates.append({"topic": topic, "mastery": mastery, "priority": priority, "reason": reason})

    for weak in updated_profile.weak_topics:
        if any(similarity(weak, c["topic"]) > 0.3 for c in candidates):
            continue
        q_score = _find_quiz_score(weak)
        mastery = q_score if q_score is not None else 25.0
        priority = "high" if mastery < 40.0 else "medium"
        reason = (
            f"Quiz score {q_score:.0f}% · flagged as weak"
            if q_score is not None
            else "Flagged as weak topic in learner profile"
        )
        candidates.append({"topic": weak, "mastery": mastery, "priority": priority, "reason": reason})

    for prev in previous_gaps or []:
        if not isinstance(prev, dict):
            continue
        ptopic = str(prev.get("topic") or "").strip()
        if not ptopic or any(similarity(ptopic, c["topic"]) > 0.3 for c in candidates):
            continue
        if any(similarity(ptopic, k) > 0.5 for k in known_lower):
            continue
        pmastery = _clamp_mastery(prev.get("mastery"))
        pprio = _normalize_priority(prev.get("priority"))
        preason = str(prev.get("reason") or "").strip() or f"From previous diagnosis ({pmastery:.0f}% mastery)"
        candidates.append({"topic": ptopic, "mastery": pmastery, "priority": pprio, "reason": preason})

    return select_attention_topics(candidates, limit=limit)
