import json
from typing import Any, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from curriculum_agent.grading import grade_assignment
from curriculum_agent.schemas import LearnerProfile
from curriculum_agent.storage import (
    authenticate_user,
    delete_learning_plan,
    get_completed_modules,
    get_user_dashboard_stats,
    list_assignment_submissions,
    list_learning_plans,
    list_quiz_attempts,
    load_learning_plan,
    load_user_profile,
    register_user,
    save_assignment_submission,
    save_learning_plan,
    save_quiz_attempt,
    save_user_profile,
    set_module_completed,
)


def test_register_and_authenticate_user(tmp_path):
    db = tmp_path / "app.db"
    user, err = register_user(db, "riya_ml", "Riya Sharma", "riya@example.com", "secret123", "secret123")
    assert err is None
    assert user is not None
    assert user["username"] == "riya_ml"

    # Login by username and by email (case-insensitive)
    assert authenticate_user(db, "RIYA_ML", "secret123")["id"] == user["id"]
    assert authenticate_user(db, "riya@example.com", "secret123")["id"] == user["id"]
    assert authenticate_user(db, "riya_ml", "wrongpass") is None

    # Duplicate username or email rejected
    _, dup_user = register_user(db, "riya_ml", "Other", "other@example.com", "secret123", "secret123")
    assert dup_user is not None
    _, dup_mail = register_user(db, "other_user", "Other", "riya@example.com", "secret123", "secret123")
    assert dup_mail is not None

    # Validation checks
    _, bad_pw = register_user(db, "new_user", "New", "new@example.com", "123", "123")
    assert bad_pw is not None
    _, mismatch = register_user(db, "new_user", "New", "new@example.com", "secret123", "different")
    assert mismatch is not None


def test_user_persistence_plans_quizzes_and_progress(tmp_path):
    db = tmp_path / "app.db"
    user, err = register_user(db, "arjun_dev", "Arjun", "arjun@example.com", "password99", "password99")
    assert err is None
    uid = user["id"]

    profile = load_user_profile(db, uid)
    assert profile["name"] == "Arjun"
    profile["subject"] = "Deep Learning"
    save_user_profile(db, uid, profile)
    assert load_user_profile(db, uid)["subject"] == "Deep Learning"

    sample_state = {
        "profile": profile,
        "analysis": {"effective_level": "intermediate", "skill_gaps": []},
        "curriculum": {
            "title": "Deep Learning Plan",
            "overview": "Focused plan",
            "modules": [{"title": "Week 1: Backprop", "topic": "backpropagation"}],
        },
        "review": {"score": 0.9, "approved": True},
    }
    plan_id = save_learning_plan(db, uid, 1, sample_state)
    plans = list_learning_plans(db, uid)
    assert len(plans) == 1
    assert plans[0]["id"] == plan_id

    loaded = load_learning_plan(db, uid, plan_id)
    assert loaded["state"]["curriculum"]["title"] == "Deep Learning Plan"

    set_module_completed(db, uid, plan_id, "Week 1: Backprop", True)
    assert "Week 1: Backprop" in get_completed_modules(db, uid, plan_id)

    save_quiz_attempt(db, uid, plan_id, 1, 85.0, {"backpropagation": 85.0})
    assert len(list_quiz_attempts(db, uid)) == 1

    ev = {
        "total_marks": 8.5,
        "max_marks": 10.0,
        "percentage": 85.0,
        "criterion_scores": [{"criterion": "Correctness", "awarded_marks": 8.5, "max_marks": 10, "comment": "Good"}],
        "overall_feedback": "Well done",
        "strengths": ["Clear math"],
        "improvements": [],
        "via": "fallback",
    }
    save_assignment_submission(
        db, uid, plan_id, "Week 1: Backprop", "Backprop in practice", "backpropagation", "My solution", ev
    )
    assert len(list_assignment_submissions(db, uid, plan_id)) == 1

    stats = get_user_dashboard_stats(db, uid)
    assert stats["plans_count"] == 1
    assert stats["quizzes_count"] == 1
    assert stats["assignments_count"] == 1
    assert stats["avg_quiz_score"] == 85.0
    assert stats["avg_assignment_score"] == 85.0
    assert stats["latest_plan_completed_modules"] == 1

    assert delete_learning_plan(db, uid, plan_id)
    assert list_learning_plans(db, uid) == []


def test_offline_assignment_grading_scores_quality():
    assignment = {
        "module_title": "Week 1: Gradient Descent",
        "title": "Gradient Descent in practice",
        "task": "Explain learning rate and loss minimization with a worked example.",
        "deliverables": ["Written explanation", "One worked numerical example", "Short reflection"],
        "rubric": [
            {"criterion": "Conceptual correctness", "marks": 4},
            {"criterion": "Worked example / implementation", "marks": 4},
            {"criterion": "Clarity and reflection", "marks": 2},
        ],
        "citations": ["S1"],
    }
    evidence = {
        "gradient descent": [
            {
                "chunk_id": "02_linear_regression.md#0",
                "source": "02_linear_regression.md",
                "page": None,
                "text": "Gradient descent iteratively updates weights using the learning rate to minimize loss.",
                "bm25_rank": 1,
                "vector_rank": 1,
                "rrf_score": 0.5,
                "rerank_score": 0.9,
            }
        ]
    }

    empty_res = grade_assignment(None, assignment, "   ", evidence)
    assert empty_res["total_marks"] == 0.0
    assert empty_res["percentage"] == 0.0

    weak_res = grade_assignment(None, assignment, "I am not sure.", evidence)
    strong_text = (
        "Gradient descent minimizes the loss function by taking steps opposite the gradient.\n"
        "The learning rate controls step size so updates converge smoothly without overshooting.\n"
        "For example, suppose w = 4.0, gradient = 2.0, and learning rate = 0.1, then new w = 4.0 - 0.1 * 2.0 = 3.8.\n"
        "Because too large a learning rate diverges, tuning it was the hardest part I learned."
    )
    strong_res = grade_assignment(None, assignment, strong_text, evidence)

    assert strong_res["via"] == "fallback"
    assert strong_res["max_marks"] == 10.0
    assert strong_res["percentage"] > weak_res["percentage"]
    assert len(strong_res["criterion_scores"]) == 3


class _FakeGraderLLM(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake-grader"

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kw: Any) -> ChatResult:
        payload = {
            "criterion_scores": [
                {"criterion": "Conceptual correctness", "awarded_marks": 99, "max_marks": 4, "comment": "Accurate"},
                {"criterion": "Clarity", "awarded_marks": 4.5, "max_marks": 6, "comment": "Clear"},
            ],
            "overall_feedback": "Great work [S1].",
            "strengths": ["Accurate reasoning"],
            "improvements": ["Add edge case"],
            "citations": ["S1", "S999"],
        }
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload)))])


def test_llm_assignment_grading_clamps_marks_and_citations():
    assignment = {
        "module_title": "Week 1: Linear Regression",
        "title": "Linear Regression",
        "task": "Explain MSE.",
        "deliverables": ["Explanation"],
        "rubric": [
            {"criterion": "Conceptual correctness", "marks": 4},
            {"criterion": "Clarity", "marks": 6},
        ],
        "citations": ["S1"],
    }
    evidence = {
        "linear regression": [
            {
                "chunk_id": "02.md#0",
                "source": "02.md",
                "page": None,
                "text": "MSE averages squared errors.",
                "bm25_rank": 1,
                "vector_rank": 1,
                "rrf_score": 0.5,
                "rerank_score": 0.9,
            }
        ]
    }
    res = grade_assignment(_FakeGraderLLM(), assignment, "MSE measures squared error.", evidence)
    assert res["via"] in ("native", "json")
    assert res["criterion_scores"][0]["awarded_marks"] == 4.0  # clamped from 99 -> max_marks 4
    assert res["total_marks"] == 8.5
    assert res["max_marks"] == 10.0
    assert "S999" not in res["citations"]
    assert "S1" in res["citations"]
