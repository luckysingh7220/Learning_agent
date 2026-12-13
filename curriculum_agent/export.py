"""Render a finished workflow state as a Markdown learning pack."""
from __future__ import annotations

from typing import Dict

from .state import number_evidence


def to_markdown(state: Dict, include_answers: bool = True) -> str:
    cur, profile = state["curriculum"], state["profile"]
    catalog = number_evidence(state.get("evidence", {}))
    lines = [f"# {cur['title']}", "", cur["overview"], "",
             f"**Learner:** {profile['name']} | **Level:** {state['analysis']['effective_level']} | "
             f"**Style:** {profile['learning_style']} | **Plan:** {profile['duration_weeks']} weeks x {profile['weekly_hours']} h", "",
             "## Skill gaps", ""]
    lines += [f"- **{g['topic']}** - mastery {g['mastery']:.0f}/100, priority {g['priority']}" for g in state["analysis"]["skill_gaps"]]
    lines += ["", f"_Strategy:_ {state['analysis']['learning_strategy']}", ""]

    explanations = {e["module_title"]: e for e in state.get("explanations", [])}
    assignments = {a["module_title"]: a for a in state.get("assignments", [])}
    for m in cur["modules"]:
        lines += [f"## {m['title']}", "", f"*Difficulty:* {m['difficulty']} | *Hours:* {m['estimated_hours']} | "
                  f"*Sources:* {', '.join(m['sources']) or '-'}", "", "**Objectives**", ""]
        lines += [f"- {o}" for o in m["objectives"]]
        if m.get("activities"):
            lines += ["", "**Activities**", ""] + [f"- {a}" for a in m["activities"]]
        e = explanations.get(m["title"])
        if e:
            lines += ["", "### Explanation", "", e["explanation"]]
            if e.get("analogy"):
                lines += ["", f"> **Analogy:** {e['analogy']}"]
            if e.get("worked_example"):
                lines += ["", f"**Worked example:** {e['worked_example']}"]
            if e.get("key_points"):
                lines += ["", "**Key points**", ""] + [f"- {k}" for k in e["key_points"]]
            if e.get("common_mistakes"):
                lines += ["", "**Common mistakes**", ""] + [f"- {k}" for k in e["common_mistakes"]]
        a = assignments.get(m["title"])
        if a:
            lines += ["", f"### Assignment: {a['title']} ({a['kind']}, {a['difficulty']})", "", a["task"], ""]
            lines += ["**Deliverables**", ""] + [f"- {d}" for d in a["deliverables"]]
            if a.get("rubric"):
                lines += ["", "| Criterion | Marks |", "|---|---|"] + [f"| {r['criterion']} | {r['marks']} |" for r in a["rubric"]]
            if a.get("hints"):
                lines += ["", "**Hints:** " + " / ".join(a["hints"])]
        lines.append("")

    lines += ["## Assessment", ""]
    for i, q in enumerate(state.get("assessment", []), 1):
        lines += [f"**Q{i}. {q['question']}** _({q['topic']}, {q['bloom_level']})_", ""]
        lines += [f"{'ABCD'[j] if j < 4 else j + 1}. {opt}" for j, opt in enumerate(q["options"])]
        if include_answers:
            lines += ["", f"<details><summary>Answer</summary>{'ABCD'[q['answer_index']] if q['answer_index'] < 4 else q['answer_index'] + 1} - {q['explanation']}</details>"]
        lines.append("")

    lines += ["## Sources", ""]
    lines += [f"- **[{sid}]** {c['source']} (chunk {c['chunk_id']})" for sid, c in catalog.items()]
    return "\n".join(lines)
