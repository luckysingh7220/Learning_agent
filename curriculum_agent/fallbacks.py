"""Deterministic, evidence-based fallbacks used when no LLM is configured or a
model reply cannot be validated. They keep the system usable offline (for demos
and tests) and act as a safety net in production.
"""
from __future__ import annotations

import math
import random
import re
from typing import Dict, List

from .schemas import (
    MCQ,
    Assessment,
    Assignment,
    AssignmentEvaluation,
    AssignmentSet,
    CriterionGrade,
    Curriculum,
    Explanation,
    ExplanationSet,
    LearnerProfile,
    Module,
    ProfileAnalysis,
    QueryRewrite,
    RubricItem,
    SkillGap,
)
from .retrieval import tokenize
from .state import best_match, similarity

GENERIC_HEADINGS = {"worked example", "common mistakes", "common beginner mistakes", "other classifiers", "variants"}
LEVELS = ["beginner", "intermediate", "advanced"]


def level_from_scores(profile: LearnerProfile) -> str:
    if not profile.quiz_scores:
        return profile.level
    avg = sum(profile.quiz_scores.values()) / len(profile.quiz_scores)
    measured = "beginner" if avg < 50 else "intermediate" if avg < 75 else "advanced"
    # never move more than one step away from the self-reported level
    a, b = LEVELS.index(profile.level), LEVELS.index(measured)
    return LEVELS[a + max(-1, min(1, b - a))]


def analyze_profile(profile: LearnerProfile, course_topics: List[str], max_gaps: int) -> ProfileAnalysis:
    known = [t.lower() for t in profile.known_topics]
    scores: Dict[str, float] = {}
    for topic, score in profile.quiz_scores.items():
        if score < 70:
            scores[topic] = score
    for topic in profile.weak_topics:
        if not any(similarity(topic, s) > 0.3 for s in scores):
            scores[topic] = 25.0
    # thin profile: top up with course topics the learner has not covered yet
    for topic in course_topics:
        if len(scores) >= min(max_gaps, 3):
            break
        already = any(similarity(topic, t) > 0.3 for t in list(scores) + known)
        if not already and topic.lower() not in GENERIC_HEADINGS:
            scores[topic] = 50.0
    gaps = [
        SkillGap(
            topic=t,
            mastery=s,
            priority="high" if s < 40 else "medium" if s < 70 else "low",
            reason=f"quiz score {s:.0f}/100" if t in profile.quiz_scores else "listed as weak or not yet covered",
        )
        for t, s in sorted(scores.items(), key=lambda kv: kv[1])
    ][:max_gaps]
    strengths = profile.known_topics + [t for t, s in profile.quiz_scores.items() if s >= 80 and t not in profile.known_topics]
    style_tip = {
        "visual": "use diagrams, plots and step-by-step visual walkthroughs",
        "reading": "use concise written notes with precise definitions",
        "hands-on": "lead with small coding exercises and experiments",
        "examples": "teach each idea through worked numerical examples",
    }[profile.learning_style]
    return ProfileAnalysis(
        effective_level=level_from_scores(profile),
        skill_gaps=gaps,
        strengths=strengths,
        learning_strategy=f"Start with the lowest-mastery topics and {style_tip}. Re-assess after every module.",
    )


def rewrite_queries(topics: List[str], subject: str, course_topics: List[str]) -> QueryRewrite:
    out = {}
    for t in topics:
        heading = best_match(t, course_topics)
        out[t] = f"{t} {heading or ''} {subject}".strip()
    return QueryRewrite(queries=out)


def plan_curriculum(profile: LearnerProfile, analysis: ProfileAnalysis, topic_ids: Dict[str, List[str]],
                    topic_order: Dict[str, int]) -> Curriculum:
    level = analysis.effective_level
    gaps = sorted(analysis.skill_gaps, key=lambda g: (topic_order.get(g.topic, 99), g.mastery))
    budget = profile.weekly_hours * profile.duration_weeks
    per_module = round(budget / max(len(gaps), 1), 1)
    verbs = {
        "beginner": ["Explain", "Identify", "Compute a simple example of"],
        "intermediate": ["Explain", "Apply", "Compare approaches to"],
        "advanced": ["Analyse", "Implement", "Critically evaluate"],
    }[level]
    activity = {
        "visual": "Sketch a diagram summarising the idea",
        "reading": "Write a one-page summary in your own words",
        "hands-on": "Implement a small experiment in a Python notebook",
        "examples": "Work through the worked example by hand, then a variation of it",
    }[profile.learning_style]
    modules = []
    for i, gap in enumerate(gaps):
        week = min(profile.duration_weeks, math.ceil((i + 1) * profile.duration_weeks / max(len(gaps), 1)))
        modules.append(Module(
            week=week,
            title=f"Week {week}: {gap.topic.title()}",
            topic=gap.topic,
            objectives=[f"{v} {gap.topic}" for v in verbs],
            difficulty=level,
            prerequisites=[gaps[i - 1].topic] if i else [],
            estimated_hours=per_module,
            activities=["Read the explanation and cited notes", activity, "Complete the assignment and the quiz"],
            sources=topic_ids.get(gap.topic, []),
        ))
    return Curriculum(
        title=f"Personalised {profile.subject} plan for {profile.name}",
        overview=f"A {profile.duration_weeks}-week, {level}-level plan focused on: "
                 + ", ".join(g.topic for g in gaps) + ".",
        modules=modules,
    )


def _sentences(text: str) -> List[str]:
    text = re.sub(r"^#+ .*$", "", text, flags=re.MULTILINE)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if 40 < len(s.strip()) < 400]


def explanations(modules: List[Module], catalog: Dict[str, Dict], level: str) -> ExplanationSet:
    out = []
    for m in modules:
        texts = [catalog[s]["text"] for s in m.sources if s in catalog]
        sents = [s for t in texts for s in _sentences(t)]
        topic_terms = set(tokenize(m.topic))
        sents.sort(key=lambda x: -len(topic_terms & set(tokenize(x))))  # most on-topic sentences first
        body = " ".join(sents[:5]) or f"No course material was found for {m.topic} (general knowledge needed)."
        example = next((s for s in sents if "example" in s.lower() or "=" in s), "")
        mistakes = [s for s in sents if any(w in s.lower() for w in ("mistake", "misleading", "too large", "leak"))][:2]
        out.append(Explanation(
            module_title=m.title,
            explanation=body + (" " + " ".join(f"[{s}]" for s in m.sources[:2]) if m.sources else ""),
            analogy="",
            worked_example=example,
            key_points=[s for s in sents[5:9]],
            common_mistakes=mistakes,
            citations=m.sources[:3],
        ))
    return ExplanationSet(explanations=out)


def assignments(modules: List[Module], level: str, style: str) -> AssignmentSet:
    kind = {"hands-on": "coding", "examples": "conceptual", "visual": "case-study", "reading": "conceptual"}[style]
    if level == "advanced":
        kind = "project"
    out = []
    for m in modules:
        out.append(Assignment(
            module_title=m.title,
            title=f"{m.topic.title()} in practice",
            kind=kind,
            difficulty=m.difficulty,
            task=(f"Using the cited course notes, {m.objectives[0].lower()} and then {m.objectives[-1].lower()}. "
                  f"Support your answer with one example of your own and explain each step."),
            deliverables=["Written answer or notebook", "One original worked example", "Short reflection on what was hardest"],
            rubric=[RubricItem(criterion="Conceptual correctness", marks=4),
                    RubricItem(criterion="Worked example / implementation", marks=4),
                    RubricItem(criterion="Clarity and reflection", marks=2)],
            hints=[f"Re-read source {m.sources[0]}" if m.sources else "Start from the definition"],
            citations=m.sources[:2],
        ))
    return AssignmentSet(assignments=out)


def assessment(modules: List[Module], catalog: Dict[str, Dict], per_module: int, seed: int = 7) -> Assessment:
    """Cloze-style MCQs built from bold key terms in the evidence (**term**)."""
    rng = random.Random(seed)
    all_terms = sorted({t for c in catalog.values() for t in re.findall(r"\*\*([^*]{2,40})\*\*", c["text"])})
    questions: List[MCQ] = []
    for m in modules:
        made = 0
        for sid in m.sources:
            for sent in _sentences(catalog.get(sid, {}).get("text", "")):
                terms = re.findall(r"\*\*([^*]{2,40})\*\*", sent)
                if not terms or made >= per_module:
                    continue
                term = terms[0]
                distractors = [t for t in all_terms if t.lower() != term.lower()]
                rng.shuffle(distractors)
                options = distractors[:3] + [term]
                rng.shuffle(options)
                stem = sent.replace(f"**{term}**", "_____").replace("**", "")
                questions.append(MCQ(
                    question=f"Fill in the blank: {stem}",
                    options=options,
                    answer_index=options.index(term),
                    explanation=f"The course notes define this as '{term}' [{sid}].",
                    topic=m.topic,
                    difficulty=m.difficulty,
                    bloom_level="remember",
                ))
                made += 1
        if made == 0:
            questions.append(MCQ(
                question=f"Which statement best describes the goal of studying {m.topic}?",
                options=[f"To understand and apply {m.topic}", "To memorise unrelated facts",
                         "To skip the fundamentals", "None of the above"],
                answer_index=0, topic=m.topic, difficulty=m.difficulty,
                explanation="Generic question: no definitional sentence was found in the evidence.",
            ))
    return Assessment(questions=questions)


def grade_assignment(assignment: Dict, submission_text: str, evidence_texts: List[str]) -> AssignmentEvaluation:
    """Deterministic rubric-based assignment scorer for offline mode."""
    rubric = assignment.get("rubric") or [
        {"criterion": "Conceptual correctness", "marks": 5},
        {"criterion": "Worked example and clarity", "marks": 5},
    ]
    sub_lower = submission_text.lower()
    sub_tokens = set(tokenize(submission_text))
    word_count = len(submission_text.split())

    ref_text = " ".join([assignment.get("task", ""), *assignment.get("deliverables", []), *evidence_texts])
    ref_tokens = set(tokenize(ref_text))
    overlap = len(sub_tokens & ref_tokens) / max(min(len(ref_tokens), 18), 1)
    concept_ratio = min(1.0, overlap * 1.35)
    depth_ratio = min(1.0, word_count / 60.0)
    has_example = any(k in sub_lower for k in ("example", "for instance", "suppose", "e.g.", "=", "def ", "return "))
    has_reflection = any(k in sub_lower for k in ("because", "therefore", "however", "challenging", "hardest", "learned"))
    structure_ratio = min(1.0, 0.35 + (0.25 if "\n" in submission_text else 0.0) + (0.2 if has_reflection else 0.0) + 0.2 * depth_ratio)

    criterion_scores: List[CriterionGrade] = []
    for item in rubric:
        crit = item["criterion"]
        max_m = max(1, int(item["marks"]))
        cl = crit.lower()
        if any(k in cl for k in ("example", "implement", "code", "practice")):
            ratio = 0.55 * concept_ratio + 0.25 * (1.0 if has_example else 0.3) + 0.20 * depth_ratio
            note = "Includes concrete illustration/implementation." if has_example else "Add a concrete worked example or code snippet."
        elif any(k in cl for k in ("clarity", "reflect", "deliverable", "structure")):
            ratio = 0.65 * structure_ratio + 0.35 * concept_ratio
            note = "Clear explanation and reasoning." if structure_ratio >= 0.7 else "Organise steps more clearly and add a short reflection."
        else:
            ratio = 0.7 * concept_ratio + 0.3 * depth_ratio
            note = "Covers key concepts from the prompt and notes." if concept_ratio >= 0.5 else "Reference more core concepts from the cited notes."
        raw = max(0.0, min(float(max_m), max_m * ratio))
        awarded = round(raw * 2) / 2
        criterion_scores.append(CriterionGrade(criterion=crit, awarded_marks=awarded, max_marks=max_m, comment=note))

    strengths = []
    improvements = []
    if concept_ratio >= 0.5:
        strengths.append("Demonstrates relevant vocabulary and concepts aligned with the assignment.")
    else:
        improvements.append("Incorporate more terminology and definitions from the module's cited notes.")
    if has_example:
        strengths.append("Supports the explanation with a concrete example or implementation.")
    else:
        improvements.append("Include at least one worked numerical or code example to verify understanding.")
    if word_count < 35:
        improvements.append("Expand your answer to fully address every deliverable.")
    elif has_reflection:
        strengths.append("Includes reasoning and reflection on why the approach works.")

    total = sum(c.awarded_marks for c in criterion_scores)
    max_total = sum(c.max_marks for c in criterion_scores) or 1
    pct = round(100 * total / max_total, 1)
    return AssignmentEvaluation(
        criterion_scores=criterion_scores,
        overall_feedback=f"Offline rubric evaluation scored {total:g}/{max_total} ({pct:.0f}%). "
                         + ("Solid mastery shown." if pct >= 75 else "Review the feedback and refine your worked example."),
        strengths=strengths or ["Submitted a complete attempt for the module task."],
        improvements=improvements or ["Try extending your solution with an edge case or comparison."],
        citations=list(assignment.get("citations", []))[:2],
    )
