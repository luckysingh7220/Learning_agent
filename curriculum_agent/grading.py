"""Assignment submission evaluation using an LLM judge with deterministic rubric fallback."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseChatModel

from . import fallbacks, prompts
from .llm import structured_call
from .schemas import AssignmentEvaluation
from .state import format_evidence, number_evidence, similarity


def grade_assignment(
    llm: Optional[BaseChatModel],
    assignment: Dict[str, Any],
    submission_text: str,
    evidence: Optional[Dict[str, List[Dict]]] = None,
    level: str = "beginner",
) -> Dict[str, Any]:
    """Grade a student's assignment submission against its rubric.

    Returns a dict with:
      criterion_scores, total_marks, max_marks, percentage,
      overall_feedback, strengths, improvements, citations, via
    """
    cleaned = (submission_text or "").strip()
    rubric = assignment.get("rubric") or [
        {"criterion": "Conceptual correctness", "marks": 5},
        {"criterion": "Worked example and clarity", "marks": 5},
    ]
    catalog = number_evidence(evidence or {})
    allowed_cites = assignment.get("citations") or list(catalog.keys())[:4]

    if not cleaned:
        zero_criteria = [
            {
                "criterion": r["criterion"],
                "awarded_marks": 0.0,
                "max_marks": int(r["marks"]),
                "comment": "No submission content provided.",
            }
            for r in rubric
        ]
        max_total = sum(int(r["marks"]) for r in rubric) or 10
        return {
            "criterion_scores": zero_criteria,
            "total_marks": 0.0,
            "max_marks": float(max_total),
            "percentage": 0.0,
            "overall_feedback": "Submission is empty. Provide your answer, deliverables, and an example before grading.",
            "strengths": [],
            "improvements": ["Write a complete response addressing the task and deliverables."],
            "citations": [],
            "via": "fallback",
        }

    evidence_texts = [catalog[sid]["text"] for sid in allowed_cites if sid in catalog]
    system = prompts.ASSIGNMENT_GRADER.format(level=level, grounding=prompts.GROUNDING_RULES)
    rubric_lines = "\n".join(f"- {r['criterion']} ({r['marks']} marks)" for r in rubric)
    deliverables_lines = "\n".join(f"- {d}" for d in assignment.get("deliverables", [])) or "- Complete response"
    user = (
        f"ASSIGNMENT TITLE: {assignment.get('title', 'Assignment')}\n"
        f"MODULE: {assignment.get('module_title', '')}\n"
        f"TASK: {assignment.get('task', '')}\n"
        f"DELIVERABLES:\n{deliverables_lines}\n"
        f"RUBRIC:\n{rubric_lines}\n\n"
        f"EVIDENCE:\n{format_evidence(catalog, allowed_cites or None, 500)}\n\n"
        f"STUDENT SUBMISSION:\n{cleaned}"
    )

    result, via = structured_call(
        llm,
        system,
        user,
        AssignmentEvaluation,
        lambda: fallbacks.grade_assignment(assignment, cleaned, evidence_texts),
    )

    # Align returned grades strictly with the assignment's rubric and clamp marks.
    aligned: List[Dict[str, Any]] = []
    returned = list(result.criterion_scores)
    for idx, item in enumerate(rubric):
        max_m = max(1, int(item["marks"]))
        match = next(
            (c for c in returned if similarity(c.criterion, item["criterion"]) > 0.4),
            returned[idx] if idx < len(returned) else None,
        )
        awarded = round(max(0.0, min(float(max_m), float(match.awarded_marks))) * 2) / 2 if match else 0.0
        aligned.append(
            {
                "criterion": item["criterion"],
                "awarded_marks": awarded,
                "max_marks": max_m,
                "comment": match.comment if match else "",
            }
        )

    total_marks = round(sum(c["awarded_marks"] for c in aligned), 1)
    max_marks = float(sum(c["max_marks"] for c in aligned) or 1)
    percentage = round(100.0 * total_marks / max_marks, 1)
    valid_cites = [c.strip("[] ") for c in result.citations if c.strip("[] ") in catalog]

    return {
        "criterion_scores": aligned,
        "total_marks": total_marks,
        "max_marks": max_marks,
        "percentage": percentage,
        "overall_feedback": result.overall_feedback,
        "strengths": result.strengths,
        "improvements": result.improvements,
        "citations": valid_cites,
        "via": via,
    }
