import json
from typing import Any, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from curriculum_agent.adaptive import grade_quiz, update_profile
from curriculum_agent.graph import build_graph, run
from curriculum_agent.llm import extract_json


def nodes(state):
    return [t["node"] for t in state["trace"]]


def test_offline_run_produces_complete_pack(kb, settings, riya):
    state = run(build_graph(kb, None, settings), riya, thread_id="t1")
    modules = state["curriculum"]["modules"]
    assert modules and len(state["explanations"]) == len(modules) == len(state["assignments"])
    assert len(state["assessment"]) >= len(modules)
    assert all(0 <= q["answer_index"] < len(q["options"]) for q in state["assessment"])
    assert all(m["sources"] for m in modules), "every module must be grounded in evidence"
    assert state["review"]["approved"] and state["review"]["score"] >= 0.8
    hours = sum(m["estimated_hours"] for m in modules)
    assert hours <= riya.weekly_hours * riya.duration_weeks * 1.2


def test_weak_evidence_triggers_query_rewrite_loop(kb, settings, riya):
    settings.evidence_threshold = 1.5  # impossible -> every topic is "weak"
    state = run(build_graph(kb, None, settings), riya, thread_id="t2")
    assert nodes(state).count("rewrite_queries") == settings.max_retrieval_attempts
    assert nodes(state).count("retrieve") == settings.max_retrieval_attempts + 1
    assert "plan_curriculum" in nodes(state)  # loop terminates


class RoutedFakeLLM(BaseChatModel):
    """Returns a bad curriculum (misses the high-priority gaps) the first time the planner
    is called and garbage for everything else, so the other nodes use their fallbacks."""

    planner_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "routed-fake"

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kw: Any) -> ChatResult:
        system = str(messages[0].content)
        text = "not json"
        if "Curriculum Planning Agent" in system:
            self.planner_calls += 1
            if self.planner_calls == 1:  # only the first planner call is bad
                text = json.dumps({"title": "Bad plan", "overview": "only one module", "modules": [
                    {"week": 1, "title": "Week 1: Neural networks", "topic": "neural networks",
                     "objectives": ["Explain neurons"], "difficulty": "advanced", "estimated_hours": 50,
                     "sources": ["S1", "S999"]}]})
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def test_reviewer_sends_bad_plan_back_to_planner(kb, settings, riya):
    state = run(build_graph(kb, RoutedFakeLLM(), settings), riya, thread_id="t3")
    assert nodes(state).count("plan_curriculum") == 2
    assert state["revision_count"] == 1
    reviews = [t for t in state["trace"] if t["node"] == "review_quality"]
    assert "sending back" in reviews[0]["summary"]
    # second plan (fallback) fixes the issues
    assert state["review"]["approved"]
    assert "S999" not in str(state["curriculum"])  # invented citation was stripped


def test_adaptive_loop_updates_learner_model(riya):
    qs = [{"question": "q1", "options": ["a", "b"], "answer_index": 0, "topic": "gradient descent"},
          {"question": "q2", "options": ["a", "b"], "answer_index": 1, "topic": "gradient descent"},
          {"question": "q3", "options": ["a", "b"], "answer_index": 0, "topic": "overfitting"}]
    result = grade_quiz(qs, {0: 0, 1: 1, 2: 1})
    assert result["topic_scores"] == {"gradient descent": 100.0, "overfitting": 0.0}
    new = update_profile(riya, result["topic_scores"])
    assert new.quiz_scores["gradient descent"] == 70.0  # 0.4*25 + 0.6*100
    assert new.quiz_scores["overfitting"] < riya.quiz_scores["overfitting"]
    assert "overfitting" in new.weak_topics


def test_extract_json_handles_fences():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
