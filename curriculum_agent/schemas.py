"""Pydantic data models shared by the agents, the UI and the tests.

Every LLM call returns one of these models, so outputs are validated before
they move to the next node in the graph.
"""
from __future__ import annotations

from typing import Dict, List, Literal

from pydantic import BaseModel, Field, field_validator

Level = Literal["beginner", "intermediate", "advanced"]


# ---------------------------------------------------------------- learner
class LearnerProfile(BaseModel):
    name: str = "Learner"
    subject: str = "Machine Learning"
    goal: str = "Understand the fundamentals"
    level: Level = "beginner"
    known_topics: List[str] = Field(default_factory=list)
    weak_topics: List[str] = Field(default_factory=list)
    quiz_scores: Dict[str, float] = Field(default_factory=dict, description="topic -> score 0..100")
    learning_style: Literal["visual", "reading", "hands-on", "examples"] = "examples"
    weekly_hours: int = 6
    duration_weeks: int = 4


class SkillGap(BaseModel):
    topic: str
    mastery: float = Field(description="Estimated mastery 0..100")
    priority: Literal["high", "medium", "low"] = "medium"
    reason: str = ""


class ProfileAnalysis(BaseModel):
    effective_level: Level
    skill_gaps: List[SkillGap]
    strengths: List[str] = Field(default_factory=list)
    learning_strategy: str = ""


# ---------------------------------------------------------------- curriculum
class Module(BaseModel):
    week: int
    title: str
    topic: str
    objectives: List[str]
    difficulty: Level = "beginner"
    prerequisites: List[str] = Field(default_factory=list)
    estimated_hours: float = 2
    activities: List[str] = Field(default_factory=list)
    sources: List[str] = Field(default_factory=list, description="Evidence ids such as S1, S2")


class Curriculum(BaseModel):
    title: str
    overview: str
    modules: List[Module]


class Explanation(BaseModel):
    module_title: str
    explanation: str
    analogy: str = ""
    worked_example: str = ""
    key_points: List[str] = Field(default_factory=list)
    common_mistakes: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)


class ExplanationSet(BaseModel):
    explanations: List[Explanation]


class RubricItem(BaseModel):
    criterion: str
    marks: int


class Assignment(BaseModel):
    module_title: str
    title: str
    kind: Literal["conceptual", "coding", "case-study", "project"] = "conceptual"
    difficulty: Level = "beginner"
    task: str
    deliverables: List[str] = Field(default_factory=list)
    rubric: List[RubricItem] = Field(default_factory=list)
    hints: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)


class AssignmentSet(BaseModel):
    assignments: List[Assignment]


class MCQ(BaseModel):
    question: str
    options: List[str]
    answer_index: int
    explanation: str = ""
    topic: str = ""
    difficulty: Level = "beginner"
    bloom_level: Literal["remember", "understand", "apply", "analyze", "evaluate", "create"] = "understand"

    @field_validator("options")
    @classmethod
    def _four_options(cls, v: List[str]) -> List[str]:
        if len(v) < 2:
            raise ValueError("an MCQ needs at least two options")
        return v


class Assessment(BaseModel):
    questions: List[MCQ]


class QueryRewrite(BaseModel):
    queries: Dict[str, str] = Field(description="topic -> improved search query")


class ReviewReport(BaseModel):
    approved: bool
    score: float
    issues: List[str] = Field(default_factory=list)
    target: Literal["none", "curriculum"] = "none"


class CriterionGrade(BaseModel):
    criterion: str
    awarded_marks: float = Field(ge=0)
    max_marks: int = Field(gt=0)
    comment: str = ""


class AssignmentEvaluation(BaseModel):
    criterion_scores: List[CriterionGrade]
    overall_feedback: str
    strengths: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
