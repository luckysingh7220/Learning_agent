"""The adaptive loop: grade a quiz attempt, update the learner model, regenerate.

    generate plan -> learner takes quiz -> grade per topic -> update mastery -> regenerate plan
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from .schemas import LearnerProfile
from .state import similarity

MASTERED, STRUGGLING = 80.0, 50.0


def grade_quiz(questions: List[Dict], answers: Dict[int, int]) -> Dict:
    """answers maps question index -> chosen option index."""
    per_topic: Dict[str, List[int]] = defaultdict(list)
    feedback = []
    for i, q in enumerate(questions):
        chosen = answers.get(i)
        correct = chosen == q["answer_index"]
        per_topic[q.get("topic") or "general"].append(int(correct))
        feedback.append({"question": q["question"], "correct": correct, "chosen": chosen,
                         "answer": q["options"][q["answer_index"]], "explanation": q.get("explanation", "")})
    topic_scores = {t: round(100 * sum(v) / len(v), 1) for t, v in per_topic.items()}
    total = sum(f["correct"] for f in feedback)
    return {"score": round(100 * total / max(len(questions), 1), 1), "topic_scores": topic_scores, "feedback": feedback}


def update_profile(profile: LearnerProfile, topic_scores: Dict[str, float], alpha: float = 0.6) -> LearnerProfile:
    """Blend new evidence into the learner model (exponential moving average) and
    move topics between known / weak lists."""
    p = profile.model_copy(deep=True)
    for topic, new in topic_scores.items():
        key = next((k for k in p.quiz_scores if similarity(k, topic) > 0.5), topic)
        old = p.quiz_scores.get(key)
        p.quiz_scores[key] = round(new if old is None else (1 - alpha) * old + alpha * new, 1)
        score = p.quiz_scores[key]
        if score >= MASTERED:
            p.weak_topics = [w for w in p.weak_topics if similarity(w, key) <= 0.5]
            if key not in p.known_topics:
                p.known_topics.append(key)
        elif score < STRUGGLING and not any(similarity(w, key) > 0.5 for w in p.weak_topics):
            p.weak_topics.append(key)
    if p.quiz_scores:
        avg = sum(p.quiz_scores.values()) / len(p.quiz_scores)
        p.level = "beginner" if avg < 50 else "intermediate" if avg < 75 else "advanced"
    return p
