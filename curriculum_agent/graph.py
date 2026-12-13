"""The agentic workflow, built as a LangGraph StateGraph.

START
  -> analyze_profile        (Learner Profiling Agent: diagnose skill gaps)
  -> plan_queries           (one search query per gap)
  -> retrieve               (hybrid BM25 + vector search + cross-encoder rerank)
  -> grade_evidence         (is the evidence strong enough?)
       |-- weak & attempts left --> rewrite_queries -> retrieve   (self-correcting loop)
       '-- ok -------------------> plan_curriculum               (Curriculum Planning Agent)
  -> plan_curriculum
       |--> generate_explanations  \
       |--> generate_assignments    >  run in parallel (fan-out / fan-in)
       '--> generate_assessment    /
  -> review_quality         (guardrails + auto-repair)
       |-- curriculum issue & revisions left --> plan_curriculum (with feedback)
       '-- approved ---------------------------> END
"""
from __future__ import annotations

import json
import re
import time
from typing import Callable, Dict, List, Optional

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import fallbacks, prompts
from .config import Settings, get_settings
from .llm import structured_call
from .retrieval import KnowledgeBase
from .schemas import (
    Assessment,
    AssignmentSet,
    Curriculum,
    ExplanationSet,
    LearnerProfile,
    ProfileAnalysis,
    QueryRewrite,
)
from .state import CurriculumState, best_match, format_evidence, ids_for_topic, number_evidence, similarity


def _trace(node: str, summary: str, started: float, **extra) -> Dict:
    return {"node": node, "summary": summary, "ms": int((time.time() - started) * 1000), **extra}


def course_topics(kb: KnowledgeBase) -> List[str]:
    """Headings found in the course material, used as a vocabulary for the agents."""
    seen: List[str] = []
    for chunk in kb.chunks:
        for h in re.findall(r"^#{1,3} (.+)$", chunk.page_content, flags=re.MULTILINE):
            h = h.strip()
            if h not in seen and h.lower() not in fallbacks.GENERIC_HEADINGS:
                seen.append(h)
    return seen


def build_graph(kb: KnowledgeBase, llm: Optional[BaseChatModel], settings: Optional[Settings] = None,
                checkpointer=None):
    s = settings or get_settings()
    topics_vocab = course_topics(kb)
    # position of each source file, used as the default syllabus order (01_..., 02_...)
    source_rank = {src: i for i, src in enumerate(kb.stats()["sources"])}

    def profile_of(state) -> LearnerProfile:
        return LearnerProfile.model_validate(state["profile"])

    def modules_of(state):
        return Curriculum.model_validate(state["curriculum"]).modules

    def context(state):
        catalog = number_evidence(state.get("evidence", {}))
        return catalog, Curriculum.model_validate(state["curriculum"]), profile_of(state), state["analysis"]["effective_level"]

    def module_block(curriculum: Curriculum, catalog) -> str:
        parts = []
        for m in curriculum.modules:
            parts.append(f"MODULE: {m.title}\nTOPIC: {m.topic}\nOBJECTIVES: {'; '.join(m.objectives)}\n"
                         f"EVIDENCE:\n{format_evidence(catalog, m.sources or None, 600)}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------ nodes
    def analyze_profile(state: CurriculumState):
        t0 = time.time()
        p = profile_of(state)
        max_gaps = max(3, min(6, p.duration_weeks * 2))
        user = (f"LEARNER PROFILE:\n{p.model_dump_json(indent=2)}\n\n"
                f"COURSE MATERIAL TOPICS:\n- " + "\n- ".join(topics_vocab))
        result, how = structured_call(
            llm, prompts.PROFILE_ANALYZER.format(max_gaps=max_gaps, weeks=p.duration_weeks, hours=p.weekly_hours),
            user, ProfileAnalysis, lambda: fallbacks.analyze_profile(p, topics_vocab, max_gaps))
        if not result.skill_gaps:  # never continue with an empty plan
            result = fallbacks.analyze_profile(p, topics_vocab, max_gaps)
            how = "fallback"
        gaps = ", ".join(f"{g.topic} ({g.mastery:.0f})" for g in result.skill_gaps)
        return {"analysis": result.model_dump(), "revision_count": 0, "retrieval_attempts": 0, "feedback": "",
                "trace": [_trace("analyze_profile", f"level={result.effective_level}; gaps: {gaps}", t0, via=how)]}

    def plan_queries(state: CurriculumState):
        t0 = time.time()
        subject = state["profile"].get("subject", "")
        queries = {g["topic"]: g["topic"] for g in state["analysis"]["skill_gaps"]}
        return {"queries": queries, "evidence": {}, "weak_topics": [],
                "trace": [_trace("plan_queries", f"{len(queries)} queries planned", t0)]}

    def retrieve(state: CurriculumState):
        t0 = time.time()
        evidence = dict(state.get("evidence", {}))
        targets = state.get("weak_topics") or list(state["queries"])
        for topic in targets:
            evidence[topic] = [c.to_dict() for c in kb.search(state["queries"][topic])]
        return {"evidence": evidence,
                "trace": [_trace("retrieve", f"hybrid search for {len(targets)} topic(s): "
                                 + "; ".join(f"{t} -> {state['queries'][t]!r}" for t in targets), t0)]}

    def grade_evidence(state: CurriculumState):
        t0 = time.time()
        scores = {t: max((c["rerank_score"] for c in chunks), default=0.0) for t, chunks in state["evidence"].items()}
        weak = [t for t, sc in scores.items() if sc < s.evidence_threshold]
        summary = ", ".join(f"{t}={sc:.2f}" for t, sc in scores.items())
        return {"evidence_scores": scores, "weak_topics": weak,
                "trace": [_trace("grade_evidence", f"scores: {summary}; weak: {weak or 'none'}", t0)]}

    def route_after_grading(state: CurriculumState) -> str:
        if state.get("weak_topics") and state.get("retrieval_attempts", 0) < s.max_retrieval_attempts:
            return "rewrite_queries"
        return "plan_curriculum"

    def rewrite_queries(state: CurriculumState):
        t0 = time.time()
        weak = state["weak_topics"]
        subject = state["profile"].get("subject", "")
        user = (f"WEAK TOPICS AND CURRENT QUERIES:\n{json.dumps({t: state['queries'][t] for t in weak}, indent=2)}\n\n"
                f"COURSE MATERIAL TOPICS:\n- " + "\n- ".join(topics_vocab))
        result, how = structured_call(llm, prompts.QUERY_REWRITER, user, QueryRewrite,
                                      lambda: fallbacks.rewrite_queries(weak, subject, topics_vocab))
        queries = dict(state["queries"])
        for t in weak:  # only accept rewrites for topics we asked about
            new = result.queries.get(t) or result.queries.get(best_match(t, list(result.queries)) or "", "")
            queries[t] = new or fallbacks.rewrite_queries([t], subject, topics_vocab).queries[t]
        return {"queries": queries, "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
                "trace": [_trace("rewrite_queries", f"rewrote {len(weak)} weak quer(ies)", t0, via=how)]}

    def plan_curriculum(state: CurriculumState):
        t0 = time.time()
        p = profile_of(state)
        analysis = ProfileAnalysis.model_validate(state["analysis"])
        evidence = state.get("evidence", {})
        catalog = number_evidence(evidence)
        topic_ids = {g.topic: ids_for_topic(evidence, catalog, g.topic) for g in analysis.skill_gaps}
        topic_order = {t: source_rank.get(catalog[ids[0]]["source"], 99) if ids else 99  # best chunk's file
                       for t, ids in topic_ids.items()}
        budget = p.weekly_hours * p.duration_weeks
        feedback = state.get("feedback", "")
        system = prompts.CURRICULUM_PLANNER.format(
            weeks=p.duration_weeks, hours=p.weekly_hours, level=analysis.effective_level, budget=budget,
            style=p.learning_style, grounding=prompts.GROUNDING_RULES,
            feedback=f"REVIEWER FEEDBACK TO FIX:\n{feedback}" if feedback else "")
        user = (f"LEARNER: {p.model_dump_json()}\n\nDIAGNOSIS: {analysis.model_dump_json()}\n\n"
                f"EVIDENCE PER TOPIC:\n" + "\n".join(f"{t}: {', '.join(ids) or 'none'}" for t, ids in topic_ids.items())
                + f"\n\nEVIDENCE:\n{format_evidence(catalog, max_chars=500)}")
        result, how = structured_call(llm, system, user, Curriculum,
                                      lambda: fallbacks.plan_curriculum(p, analysis, topic_ids, topic_order))
        if not result.modules:
            result, how = fallbacks.plan_curriculum(p, analysis, topic_ids, topic_order), "fallback"
        for m in result.modules:  # keep only real evidence ids, attach evidence if the model forgot
            m.sources = [x.strip("[] ") for x in m.sources if x.strip("[] ") in catalog] or ids_for_topic(evidence, catalog, m.topic)
        hours = sum(m.estimated_hours for m in result.modules)
        return {"curriculum": result.model_dump(),
                "trace": [_trace("plan_curriculum", f"{len(result.modules)} modules, {hours:g} h "
                                 f"(budget {budget} h){' [revision]' if feedback else ''}", t0, via=how)]}

    def generate_explanations(state: CurriculumState):
        t0 = time.time()
        catalog, cur, p, level = context(state)
        system = prompts.EXPLAINER.format(level=level, style=p.learning_style, grounding=prompts.GROUNDING_RULES)
        result, how = structured_call(llm, system, module_block(cur, catalog), ExplanationSet,
                                      lambda: fallbacks.explanations(cur.modules, catalog, level))
        return {"explanations": [e.model_dump() for e in result.explanations],
                "trace": [_trace("generate_explanations", f"{len(result.explanations)} explanations", t0, via=how)]}

    def generate_assignments(state: CurriculumState):
        t0 = time.time()
        catalog, cur, p, level = context(state)
        system = prompts.ASSIGNMENT_GENERATOR.format(level=level, style=p.learning_style, grounding=prompts.GROUNDING_RULES)
        result, how = structured_call(llm, system, module_block(cur, catalog), AssignmentSet,
                                      lambda: fallbacks.assignments(cur.modules, level, p.learning_style))
        return {"assignments": [a.model_dump() for a in result.assignments],
                "trace": [_trace("generate_assignments", f"{len(result.assignments)} assignments", t0, via=how)]}

    def generate_assessment(state: CurriculumState):
        t0 = time.time()
        catalog, cur, p, level = context(state)
        n = s.questions_per_module
        system = prompts.ASSESSMENT_GENERATOR.format(n=n, total=n * len(cur.modules), grounding=prompts.GROUNDING_RULES)
        result, how = structured_call(llm, system, module_block(cur, catalog), Assessment,
                                      lambda: fallbacks.assessment(cur.modules, catalog, n))
        return {"assessment": [q.model_dump() for q in result.questions],
                "trace": [_trace("generate_assessment", f"{len(result.questions)} questions", t0, via=how)]}

    def review_quality(state: CurriculumState):
        """Deterministic guardrails. Fixable problems are repaired in place; problems in the
        plan itself send the workflow back to the planner with feedback."""
        t0 = time.time()
        catalog, cur, p, level = context(state)
        analysis = ProfileAnalysis.model_validate(state["analysis"])
        checks: Dict[str, bool] = {}
        plan_issues: List[str] = []
        notes: List[str] = []

        # 1. every high-priority gap is covered by a module
        module_text = [f"{m.title} {m.topic}" for m in cur.modules]
        missing = [g.topic for g in analysis.skill_gaps if g.priority == "high"
                   and not any(similarity(g.topic, t) > 0.15 for t in module_text)]
        checks["high-priority gaps covered"] = not missing
        if missing:
            plan_issues.append(f"Add modules for these high-priority gaps: {', '.join(missing)}")

        # 2. time budget respected
        budget = p.weekly_hours * p.duration_weeks
        hours = sum(m.estimated_hours for m in cur.modules)
        checks["within time budget"] = hours <= budget * 1.2
        if hours > budget * 1.2:
            plan_issues.append(f"Total hours {hours:g} exceed the budget of {budget} hours; reduce scope.")

        # 3. difficulty suits the learner
        too_hard = [m.title for m in cur.modules if level == "beginner" and m.difficulty == "advanced"]
        checks["difficulty matches level"] = not too_hard
        if too_hard:
            plan_issues.append(f"These modules are too advanced for a beginner: {', '.join(too_hard)}")

        # 4. every module has an explanation and an assignment
        titles = [m.title for m in cur.modules]
        exp_titles = [e["module_title"] for e in state.get("explanations", [])]
        asg_titles = [a["module_title"] for a in state.get("assignments", [])]
        checks["explanation per module"] = all(best_match(t, exp_titles, 0.3) for t in titles)
        checks["assignment per module"] = all(best_match(t, asg_titles, 0.3) for t in titles)

        # 5. repair: drop malformed questions, remove citations that do not exist
        valid_q = [q for q in state.get("assessment", [])
                   if 0 <= q["answer_index"] < len(q["options"]) and len(set(q["options"])) == len(q["options"])]
        dropped = len(state.get("assessment", [])) - len(valid_q)
        if dropped:
            notes.append(f"dropped {dropped} malformed question(s)")
        checks["assessment has questions"] = len(valid_q) >= len(cur.modules)

        def clean(items):
            fixed = 0
            for item in items:
                good = [c for c in item.get("citations", []) if c.strip("[]") in catalog]
                fixed += len(item.get("citations", [])) - len(good)
                item["citations"] = good
            return fixed
        explanations = [dict(e) for e in state.get("explanations", [])]
        assignments = [dict(a) for a in state.get("assignments", [])]
        bad_cites = clean(explanations) + clean(assignments)
        if bad_cites:
            notes.append(f"removed {bad_cites} invalid citation(s)")
        cited = sum(1 for e in explanations if e["citations"])
        checks["explanations are cited"] = cited >= max(1, len(explanations) // 2)

        score = round(sum(checks.values()) / len(checks), 2)
        revisions = state.get("revision_count", 0)
        send_back = bool(plan_issues) and revisions < s.max_revisions
        review = {"approved": not plan_issues, "score": score, "checks": checks,
                  "issues": plan_issues, "repairs": notes, "revision": revisions}
        update = {"review": review, "assessment": valid_q, "explanations": explanations, "assignments": assignments,
                  "trace": [_trace("review_quality", f"score={score}; issues={len(plan_issues)}; "
                                   f"repairs={notes or 'none'}{'; sending back to planner' if send_back else ''}", t0)]}
        if send_back:
            update["feedback"] = "\n".join(plan_issues)
            update["revision_count"] = revisions + 1
        return update

    def route_after_review(state: CurriculumState) -> str:
        review = state["review"]
        if review["issues"] and review["revision"] < s.max_revisions:
            return "plan_curriculum"
        return END

    # ------------------------------------------------------------ wiring
    g = StateGraph(CurriculumState)
    for name, fn in [("analyze_profile", analyze_profile), ("plan_queries", plan_queries), ("retrieve", retrieve),
                     ("grade_evidence", grade_evidence), ("rewrite_queries", rewrite_queries),
                     ("plan_curriculum", plan_curriculum), ("generate_explanations", generate_explanations),
                     ("generate_assignments", generate_assignments), ("generate_assessment", generate_assessment),
                     ("review_quality", review_quality)]:
        g.add_node(name, fn)

    g.add_edge(START, "analyze_profile")
    g.add_edge("analyze_profile", "plan_queries")
    g.add_edge("plan_queries", "retrieve")
    g.add_edge("retrieve", "grade_evidence")
    g.add_conditional_edges("grade_evidence", route_after_grading, ["rewrite_queries", "plan_curriculum"])
    g.add_edge("rewrite_queries", "retrieve")
    for worker in ("generate_explanations", "generate_assignments", "generate_assessment"):
        g.add_edge("plan_curriculum", worker)
    g.add_edge(["generate_explanations", "generate_assignments", "generate_assessment"], "review_quality")
    g.add_conditional_edges("review_quality", route_after_review, ["plan_curriculum", END])
    return g.compile(checkpointer=checkpointer or MemorySaver())


def run(graph, profile: LearnerProfile, thread_id: str = "default",
        on_step: Optional[Callable[[str, Dict], None]] = None) -> Dict:
    """Run the workflow, calling `on_step(node, update)` after each node (for live progress)."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    for chunk in graph.stream({"profile": profile.model_dump(), "trace": []}, config, stream_mode="updates"):
        for node, update in chunk.items():
            if on_step and update:
                on_step(node, update)
    return graph.get_state(config).values
