from curriculum_agent import fallbacks
from curriculum_agent.adaptive import grade_quiz, update_profile
from curriculum_agent.attention import preview_attention_from_quiz, select_attention_topics
from curriculum_agent.schemas import LearnerProfile


def test_prioritizes_high_and_sorts_ascending_mastery():
    gaps = [
        {"topic": "Neural Networks", "mastery": 60, "priority": "medium", "reason": "needs practice"},
        {"topic": "Gradient Descent", "mastery": 42, "priority": "high", "reason": "low quiz score"},
        {"topic": "Overfitting", "mastery": 20, "priority": "high", "reason": "missed core concept"},
        {"topic": "Linear Regression", "mastery": 15, "priority": "high", "reason": "not yet covered"},
    ]
    selected, monitor = select_attention_topics(gaps)
    assert not monitor
    assert [t["topic"] for t in selected] == ["Linear Regression", "Overfitting", "Gradient Descent"]


def test_includes_below_50_mastery_even_when_medium_or_low():
    gaps = [
        {"topic": "Evaluation Metrics", "mastery": 62, "priority": "medium", "reason": "moderate"},
        {"topic": "Regularisation", "mastery": 35, "priority": "low", "reason": "low quiz score"},
        {"topic": "Feature Scaling", "mastery": 48, "priority": "medium", "reason": "below half"},
        {"topic": "Logistic Regression", "mastery": 28, "priority": "high", "reason": "critical gap"},
    ]
    selected, monitor = select_attention_topics(gaps)
    assert not monitor
    assert [t["topic"] for t in selected] == ["Logistic Regression", "Feature Scaling", "Regularisation"]


def test_monitor_mode_when_no_topic_is_flagged():
    gaps = [
        {"topic": "Topic A", "mastery": 68, "priority": "low", "reason": "almost mastered"},
        {"topic": "Topic B", "mastery": 54, "priority": "medium", "reason": "review needed"},
        {"topic": "Topic C", "mastery": 51, "priority": "low", "reason": "borderline"},
        {"topic": "Topic D", "mastery": 62, "priority": "medium", "reason": "ok"},
    ]
    selected, monitor = select_attention_topics(gaps)
    assert monitor is True
    assert [t["topic"] for t in selected] == ["Topic C", "Topic B", "Topic D"]
    assert all(t["priority"] != "high" for t in selected)


def test_clamps_mastery_and_handles_empty_or_malformed_data():
    assert select_attention_topics(None) == ([], False)
    assert select_attention_topics([]) == ([], False)
    assert select_attention_topics([{"topic": ""}, "bad-row"]) == ([], False)

    gaps = [
        {"topic": "Overflow", "mastery": 145, "priority": "medium", "reason": ""},
        {"topic": "Negative", "mastery": -20, "priority": "low", "reason": ""},
        {"topic": "InvalidNum", "mastery": "not-a-number", "priority": "unknown", "reason": ""},
    ]
    selected, monitor = select_attention_topics(gaps)
    assert not monitor
    by_name = {t["topic"]: t for t in selected}
    assert by_name["Negative"]["mastery"] == 0.0
    assert by_name["InvalidNum"]["mastery"] == 0.0
    assert by_name["InvalidNum"]["priority"] == "low"
    assert by_name["Overflow"]["mastery"] == 100.0


def test_adaptive_quiz_update_changes_attention_topics():
    profile = LearnerProfile(
        name="Riya",
        subject="Machine Learning",
        level="beginner",
        weak_topics=["gradient descent", "overfitting"],
        quiz_scores={"gradient descent": 25.0, "overfitting": 45.0, "linear regression": 60.0},
    )
    course_topics = ["Linear Regression", "Gradient Descent", "Overfitting", "Neural Networks"]
    analysis_v1 = fallbacks.analyze_profile(profile, course_topics, max_gaps=4).model_dump()
    v1_topics, _ = select_attention_topics(analysis_v1["skill_gaps"])
    assert v1_topics[0]["topic"] == "gradient descent"

    # Riya masters gradient descent in the quiz, struggles on linear regression
    qs = [
        {"question": "q1", "options": ["a", "b"], "answer_index": 0, "topic": "gradient descent"},
        {"question": "q2", "options": ["a", "b"], "answer_index": 1, "topic": "linear regression"},
    ]
    graded = grade_quiz(qs, {0: 0, 1: 0})
    updated = update_profile(profile, graded["topic_scores"])
    analysis_v2 = fallbacks.analyze_profile(updated, course_topics, max_gaps=4).model_dump()
    v2_topics, _ = select_attention_topics(analysis_v2["skill_gaps"])
    assert v2_topics[0]["topic"] != "gradient descent"
    assert any(t["topic"] == "linear regression" for t in v2_topics)


def test_preview_attention_from_quiz_updates_immediately_before_adapt():
    profile = LearnerProfile(
        name="Riya",
        subject="Machine Learning",
        level="beginner",
        weak_topics=["gradient descent", "overfitting"],
        quiz_scores={"gradient descent": 25.0, "overfitting": 45.0},
    )
    qs = [
        {"question": "q1", "options": ["a", "b"], "answer_index": 0, "topic": "gradient descent"},
        {"question": "q2", "options": ["a", "b"], "answer_index": 1, "topic": "overfitting"},
    ]
    graded = grade_quiz(qs, {0: 0, 1: 0})  # 100% gradient descent, 0% overfitting
    updated = update_profile(profile, graded["topic_scores"])
    preview, monitor = preview_attention_from_quiz(updated, graded["topic_scores"])
    assert not monitor
    assert preview[0]["topic"] == "overfitting"
    assert preview[0]["priority"] == "high"
    assert "Quiz score 0%" in preview[0]["reason"]
