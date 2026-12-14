"""Streamlit UI for LearnerAI — Adaptive Curriculum & Assignment Studio.

    streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import importlib
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from curriculum_agent import (
    KnowledgeBase,
    LearnerProfile,
    Settings,
    build_graph,
    get_llm,
    grade_assignment,
    grade_quiz,
    run,
    update_profile,
)
import curriculum_agent.attention as _attention_mod

if not hasattr(_attention_mod, "preview_attention_from_quiz"):
    _attention_mod = importlib.reload(_attention_mod)
preview_attention_from_quiz = _attention_mod.preview_attention_from_quiz
select_attention_topics = _attention_mod.select_attention_topics
from curriculum_agent.export import to_markdown
from curriculum_agent.state import number_evidence
from curriculum_agent.storage import (
    authenticate_user,
    delete_learning_plan,
    get_completed_modules,
    get_user_dashboard_stats,
    init_db,
    list_assignment_submissions,
    list_learning_plans,
    load_learning_plan,
    load_user_profile,
    register_user,
    save_assignment_submission,
    save_learning_plan,
    save_quiz_attempt,
    save_user_profile,
    set_module_completed,
)

ROOT = Path(__file__).parent
PROFILES = ROOT / "data" / "profiles"
KEY_ENV = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "google": "GOOGLE_API_KEY"}
NODE_LABELS = {
    "analyze_profile": "Profiling learner and diagnosing skill gaps",
    "plan_queries": "Planning retrieval queries",
    "retrieve": "Hybrid retrieval (BM25 + vector) and reranking",
    "grade_evidence": "Grading evidence quality",
    "rewrite_queries": "Rewriting weak queries (self-correction)",
    "plan_curriculum": "Planning the curriculum",
    "generate_explanations": "Writing explanations",
    "generate_assignments": "Designing assignments",
    "generate_assessment": "Building the assessment",
    "review_quality": "Quality review and guardrails",
}

st.set_page_config(
    page_title="LearnerAI — Adaptive Learning Studio",
    page_icon="L",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load the LearnerAI editorial theme (safe to omit if missing).
_THEME_PATH = ROOT / "assets" / "theme.css"
if _THEME_PATH.is_file():
    st.markdown(f"<style>{_THEME_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Streamlit Community Cloud secrets are copied into environment variables so the
# existing Settings / LLM factory can use the same configuration locally and online.
_SECRET_ENV_VARS = (
    "LLM_PROVIDER", "LLM_MODEL", "GROQ_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY",
    "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "RERANKER", "RERANKER_MODEL",
    "TOP_K", "BM25_WEIGHT", "EVIDENCE_THRESHOLD", "MAX_RETRIEVAL_ATTEMPTS", "MAX_REVISIONS",
    "DB_PATH",
)
for _secret_name in _SECRET_ENV_VARS:
    try:
        _secret_value = st.secrets.get(_secret_name)
    except Exception:
        _secret_value = None
    if _secret_value is not None and str(_secret_value).strip():
        os.environ[_secret_name] = str(_secret_value).strip()

ss = st.session_state
ss.setdefault("auth_mode", None)  # None | "user" | "guest"
ss.setdefault("auth_user", None)
ss.setdefault("upload_session_id", uuid.uuid4().hex)
ss.setdefault("result", None)
ss.setdefault("current_plan_id", None)
ss.setdefault("version", 0)
ss.setdefault("history", [])
ss.setdefault("graded", None)
ss.setdefault("assignment_grades", {})

base_settings = Settings()
init_db(base_settings.db_path)


def _initials(name: str) -> str:
    parts = [p[0].upper() for p in name.strip().split() if p]
    return "".join(parts[:2]) or "L"


def _load_sample_profiles() -> Dict[str, Dict[str, Any]]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(PROFILES.glob("*.json"))}


def _default_profile(display_name: Optional[str] = None) -> Dict[str, Any]:
    samples = _load_sample_profiles()
    starter = dict(samples.get("beginner_riya") or next(iter(samples.values())))
    if display_name:
        starter["name"] = display_name
    return starter


def _sign_in_user(user: Dict[str, Any], db_path: Path) -> None:
    ss.auth_mode = "user"
    ss.auth_user = user
    ss.result = None
    ss.current_plan_id = None
    ss.graded = None
    ss.assignment_grades = {}
    ss.history = []

    saved_profile = load_user_profile(db_path, user["id"])
    ss.profile = saved_profile or _default_profile(user["display_name"])

    plans = list_learning_plans(db_path, user["id"])
    ss.version = max((p["version"] for p in plans), default=0)


def _enter_guest_mode() -> None:
    ss.auth_mode = "guest"
    ss.auth_user = None
    ss.result = None
    ss.current_plan_id = None
    ss.graded = None
    ss.assignment_grades = {}
    ss.history = []
    ss.version = 0
    ss.profile = _default_profile()


def _sign_out() -> None:
    for key in ("auth_mode", "auth_user", "result", "current_plan_id", "graded", "profile", "graph_def", "view"):
        ss.pop(key, None)
    ss.assignment_grades = {}
    ss.history = []
    ss.version = 0


def _activate_saved_plan(user_id: int, plan_id: int, db_path: Path) -> bool:
    loaded = load_learning_plan(db_path, user_id, plan_id)
    if not loaded:
        return False
    ss.result = loaded["state"]
    ss.current_plan_id = loaded["id"]
    ss.version = loaded["version"]
    ss.profile = loaded["state"].get("profile") or ss.get("profile") or _default_profile()
    ss.graded = None
    return True


_LOGO_SVG = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FAF8F5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/><path d="M9 10h6"/><path d="M9 14h4"/></svg>'


def _render_landing_auth(db_path: Path) -> None:
    # Hide the workspace sidebar while on the pre-login landing page.
    st.markdown(
        """<style>
             [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
             .block-container { max-width: 1160px !important; padding-top: 1.35rem !important; }
           </style>""",
        unsafe_allow_html=True,
    )

    nav_left, nav_right = st.columns([4.4, 1], vertical_alignment="center")
    with nav_left:
        st.markdown(
            f'<div class="la-topbar"><div class="la-brand-inline">'
            f'<div class="la-brand-mark-dark">{_LOGO_SVG}</div>'
            f'<div class="la-wordmark">LearnerAI<span class="la-wordmark-dot">.</span></div>'
            f'<span class="la-nav-tag">Study Studio</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.button("Guest demo", key="top_guest_btn", width="stretch"):
            _enter_guest_mode()
            st.rerun()

    st.markdown('<hr style="margin:0.75rem 0 1.75rem !important;" />', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.24, 0.94], gap="large")
    with col_left:
        icon_diag = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>'
        icon_notes = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/></svg>'
        icon_loop = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/></svg>'
        st.markdown(
            f'<div class="la-eyebrow"><span class="la-eyebrow-dot"></span>ADAPTIVE CURRICULUM · HYBRID RAG · RUBRIC GRADING</div>'
            f'<h1 class="la-display">Build a study path that <em>actually fits you.</em></h1>'
            f'<p class="la-lead">Upload your lecture notes or start with sample ML material. LearnerAI maps your skill gaps, writes cited study modules, grades your assignments by rubric, and adapts after every attempt.</p>'
            f'<div class="la-preview-card">'
            f'<div class="la-preview-top"><span class="la-preview-kicker">SAMPLE WORKSPACE · MACHINE LEARNING</span><span class="la-preview-pill">PLAN v2 · ADAPTIVE</span></div>'
            f'<div class="la-preview-rows">'
            f'<div class="la-preview-row"><div><div class="la-preview-row-title">01 · Gradient Descent &amp; Step Size</div><div class="la-preview-row-sub">Source [S2] · 3.5 hrs · Worked example included</div></div><span class="la-preview-score">84% mastery</span></div>'
            f'<div class="la-preview-row"><div><div class="la-preview-row-title">02 · Assignment: Loss Surface Analysis</div><div class="la-preview-row-sub">Rubric evaluated · 3 criteria · 2 strengths noted</div></div><span class="la-preview-score">8.5 / 10</span></div>'
            f'</div></div>'
            f'<div class="la-mini-grid">'
            f'<div class="la-mini-card"><div class="la-mini-icon teal">{icon_diag}</div><div class="la-mini-title">Skill Diagnosis</div><div class="la-mini-copy">Pinpoints weak topics before planning a single hour.</div></div>'
            f'<div class="la-mini-card"><div class="la-mini-icon amber">{icon_notes}</div><div class="la-mini-title">Cited Study Packs</div><div class="la-mini-copy">Explanations &amp; quizzes grounded in your own notes.</div></div>'
            f'<div class="la-mini-card"><div class="la-mini-icon ink">{icon_loop}</div><div class="la-mini-title">Rubric + Quiz Loop</div><div class="la-mini-copy">Scores feed directly back into your next plan.</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_right:
        with st.container(border=True):
            st.markdown(
                """<div class="la-auth-header">
                     <h2 class="la-auth-title">Welcome to LearnerAI</h2>
                     <p class="la-auth-sub">Sign in to load your saved curricula, or create a free study account.</p>
                   </div>""",
                unsafe_allow_html=True,
            )
            login_tab, signup_tab = st.tabs(["Sign in", "Create account"])
            with login_tab:
                with st.form("login_form"):
                    identifier = st.text_input("Username or email", placeholder="riya_ml or riya@university.edu")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    login_submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
                if login_submitted:
                    user = authenticate_user(db_path, identifier, password)
                    if user:
                        _sign_in_user(user, db_path)
                        st.rerun()
                    else:
                        st.error("Invalid username/email or password.")

            with signup_tab:
                with st.form("signup_form"):
                    display_name = st.text_input("Full name", placeholder="Riya Sharma")
                    username = st.text_input("Username", placeholder="3-30 chars (letters, numbers, _ or -)")
                    email = st.text_input("Email", placeholder="riya@university.edu")
                    pw1 = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                    pw2 = st.text_input("Confirm password", type="password", placeholder="Re-enter your password")
                    signup_submitted = st.form_submit_button("Create account", type="primary", width="stretch")
                if signup_submitted:
                    user, err = register_user(db_path, username, display_name, email, pw1, pw2)
                    if err:
                        st.error(err)
                    else:
                        _sign_in_user(user, db_path)
                        st.rerun()

            st.divider()
            st.caption("Just exploring? Start immediately without saving account history.")
            if st.button("Continue as Guest", key="card_guest_btn", width="stretch"):
                _enter_guest_mode()
                st.rerun()


def _render_progress_dashboard(user_id: int, db_path: Path) -> None:
    stats = get_user_dashboard_stats(db_path, user_id)
    st.markdown(
        """<div class="la-section-head">
             <div><div class="la-section-kicker">LEARNER RECORD</div>
             <h2 class="la-section-title">Progress &amp; Saved History</h2></div>
             <div class="la-section-note">Saved plans · quiz mastery · graded work</div>
           </div>""",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Saved plans", stats["plans_count"])
    c2.metric(
        "Quizzes taken",
        stats["quizzes_count"],
        f"avg {stats['avg_quiz_score']:.0f}%" if stats["avg_quiz_score"] is not None else "no attempts",
    )
    c3.metric(
        "Graded assignments",
        stats["assignments_count"],
        f"avg {stats['avg_assignment_score']:.0f}%" if stats["avg_assignment_score"] is not None else "no submissions",
    )
    c4.metric("Completed modules", stats["latest_plan_completed_modules"], "latest plan")

    if not stats["plans"] and not stats["quizzes"] and not stats["assignments"]:
        st.info("No saved plans or assessments yet. Generate your first learning pack to start tracking progress.")
        return

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        if stats["quizzes"]:
            st.subheader("Quiz score trend")
            q_df = pd.DataFrame(list(reversed(stats["quizzes"])))
            q_df["attempt"] = [f"#{i + 1} (v{v})" for i, v in enumerate(q_df["plan_version"])]
            st.line_chart(q_df.set_index("attempt")["score"])
    with chart_col2:
        if stats["assignments"]:
            st.subheader("Assignment scores")
            a_df = pd.DataFrame(list(reversed(stats["assignments"])))
            a_df["submission"] = [f"#{i + 1}: {t[:18]}" for i, t in enumerate(a_df["assignment_title"])]
            st.bar_chart(a_df.set_index("submission")["percentage"])

    if stats["plans"]:
        st.subheader("Saved learning plans")
        for plan in stats["plans"]:
            is_active = ss.current_plan_id == plan["id"]
            with st.container(border=True):
                left, mid, right = st.columns([3.4, 1.1, 0.9], vertical_alignment="center")
                badge = " · Active" if is_active else ""
                left.markdown(f"**v{plan['version']} — {plan['title']}**{badge}")
                left.caption(
                    f"{plan['subject']} · {plan['effective_level']} · "
                    f"{plan['module_count']} modules · Quality {plan['quality_score']:.0%} · {plan['created_at']}"
                )
                if mid.button("Load plan", key=f"load_plan_{plan['id']}", disabled=is_active, width="stretch"):
                    if _activate_saved_plan(user_id, plan["id"], db_path):
                        st.rerun()
                if right.button("Delete", key=f"del_plan_{plan['id']}", width="stretch"):
                    delete_learning_plan(db_path, user_id, plan["id"])
                    if is_active:
                        ss.result = None
                        ss.current_plan_id = None
                    st.rerun()

    if stats["quizzes"]:
        with st.expander("Recent quiz attempts", expanded=False):
            q_rows = [
                {
                    "Plan": f"v{q['plan_version']}",
                    "Score (%)": q["score"],
                    "Topics": ", ".join(f"{k}: {v:.0f}%" for k, v in q["topic_scores"].items()),
                    "Date": q["created_at"],
                }
                for q in stats["quizzes"]
            ]
            st.dataframe(pd.DataFrame(q_rows), width="stretch", hide_index=True)

    if stats["assignments"]:
        with st.expander("Graded assignment history", expanded=False):
            a_rows = [
                {
                    "Assignment": a["assignment_title"],
                    "Topic": a["topic"],
                    "Marks": f"{a['score']:g}/{a['max_marks']:g}",
                    "Score (%)": a["percentage"],
                    "Method": a["graded_via"],
                    "Date": a["created_at"],
                }
                for a in stats["assignments"]
            ]
            st.dataframe(pd.DataFrame(a_rows), width="stretch", hide_index=True)


def _render_attention_cards(topics: list[Dict[str, Any]], is_monitor_mode: bool) -> None:
    if is_monitor_mode:
        st.caption("No high-priority or below-50% gaps are currently flagged. Showing your lowest-mastery areas to monitor.")

    cols = st.columns(3, gap="medium")
    for idx, item in enumerate(topics):
        prio = item["priority"]
        prio_label = f"Monitor · {prio.title()}" if is_monitor_mode else f"{prio.title()} Priority"
        mastery_val = float(item["mastery"])
        topic_raw = item["topic"]
        topic_display = topic_raw.title() if topic_raw == topic_raw.lower() else topic_raw
        card_html = (
            f'<div class="la-attn-card la-attn-{prio}">'
            f'<div>'
            f'<div class="la-attn-top">'
            f'<span class="la-attn-rank">FOCUS {idx + 1:02d}</span>'
            f'<span class="la-attn-pill {prio}">{html.escape(prio_label)}</span>'
            f'</div>'
            f'<h3 class="la-attn-topic">{html.escape(topic_display)}</h3>'
            f'<div class="la-attn-meter-row">'
            f'<span class="la-attn-meter-label">Estimated mastery</span>'
            f'<span class="la-attn-meter-val">{mastery_val:.0f}%</span>'
            f'</div>'
            f'<div class="la-attn-track" role="progressbar" aria-valuenow="{mastery_val:.0f}" aria-valuemin="0" aria-valuemax="100">'
            f'<div class="la-attn-fill {prio}" style="width:{mastery_val:.1f}%;"></div>'
            f'</div>'
            f'</div>'
            f'<p class="la-attn-reason">{html.escape(item["reason"])}</p>'
            f'</div>'
        )
        with cols[idx]:
            st.markdown(card_html, unsafe_allow_html=True)


def _render_attention_section(analysis: Dict[str, Any]) -> None:
    """Render the 'Topics Needing More Attention' section from diagnosis skill gaps."""
    skill_gaps = analysis.get("skill_gaps") if isinstance(analysis, dict) else None
    topics, is_monitor_mode = select_attention_topics(skill_gaps, limit=3)

    if is_monitor_mode:
        kicker = "AREAS TO MONITOR · NO CRITICAL FLAGS"
        note = "Lowest-mastery topics to keep on your radar"
    else:
        kicker = "FOCUS AREAS · PRIORITY DIAGNOSIS"
        note = f"Top {len(topics)} topic(s) prioritized from skill gaps" if topics else "No skill gaps flagged"

    st.markdown(
        f'<div class="la-section-head">'
        f'<div><div class="la-section-kicker">{kicker}</div>'
        f'<h2 class="la-section-title">Topics Needing More Attention</h2></div>'
        f'<div class="la-section-note">{html.escape(note)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if not topics:
        st.markdown(
            '<div class="la-callout"><div class="la-callout-label">Diagnosis status</div>'
            '<div class="la-callout-body">No weak topics or skill gaps were returned in this diagnosis. '
            'Complete a quiz or add target topics to surface priority areas.</div></div>',
            unsafe_allow_html=True,
        )
        return

    _render_attention_cards(topics, is_monitor_mode)


def _render_evaluation_card(ev: Dict[str, Any], topic: str, idx: int, generate_fn) -> None:
    m1, m2, m3 = st.columns(3)
    m1.metric("Marks", f"{ev['total_marks']:g} / {ev['max_marks']:g}")
    m2.metric("Percentage", f"{ev['percentage']:.0f}%")
    m3.metric("Graded via", ev.get("via", "fallback"))

    if ev.get("criterion_scores"):
        st.dataframe(pd.DataFrame(ev["criterion_scores"]), width="stretch", hide_index=True)
    st.info(ev["overall_feedback"])
    if ev.get("strengths"):
        st.success("**Strengths**\n" + "\n".join(f"- {s}" for s in ev["strengths"]))
    if ev.get("improvements"):
        st.warning("**Improvements**\n" + "\n".join(f"- {imp}" for imp in ev["improvements"]))

    if topic and st.button(
        f"Apply {ev['percentage']:.0f}% on '{topic}' to learner model & adapt",
        key=f"adapt_asg_{ss.version}_{idx}",
        type="primary",
    ):
        new_profile = update_profile(
            LearnerProfile.model_validate(ss.profile),
            {topic: float(ev["percentage"])},
            alpha=0.45,
        )
        ss.graded = None
        generate_fn(new_profile)
        st.rerun()


# ------------------------------------------------------------------ auth gate
if ss.auth_mode is None:
    _render_landing_auth(base_settings.db_path)
    st.stop()

is_signed_in = ss.auth_mode == "user" and ss.auth_user is not None
user_id: Optional[int] = ss.auth_user["id"] if is_signed_in else None

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(
        f'<div class="la-sidebar-brand">'
        f'<div class="la-brand-left"><div class="la-logo-badge">{_LOGO_SVG}</div>'
        f'<div class="la-wordmark la-wordmark-light">LearnerAI<span class="la-wordmark-dot">.</span></div></div>'
        f'<span class="la-version-pill">STUDIO</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if is_signed_in:
        u = ss.auth_user
        user_plans = list_learning_plans(base_settings.db_path, u["id"])
        st.markdown(
            f"""<div class="la-account-card">
                 <div class="la-avatar">{_initials(u['display_name'])}</div>
                 <div style="min-width:0;">
                   <div class="la-account-name">{u['display_name']}</div>
                   <div class="la-account-meta">@{u['username']} · {len(user_plans)} plan(s)</div>
                 </div>
               </div>""",
            unsafe_allow_html=True,
        )
        if user_plans:
            plan_labels = {p["id"]: f"v{p['version']} · {p['title'][:26]}" for p in user_plans}
            selected_pid = st.selectbox(
                "Saved plans",
                list(plan_labels.keys()),
                format_func=lambda pid: plan_labels[pid],
                key="sidebar_plan_pick",
            )
            if st.button("Open selected plan", width="stretch"):
                if _activate_saved_plan(u["id"], selected_pid, base_settings.db_path):
                    st.rerun()
        if st.button("Sign out", width="stretch"):
            _sign_out()
            st.rerun()
    else:
        st.markdown(
            """<div class="la-account-card">
                 <div class="la-avatar la-avatar-guest">G</div>
                 <div style="min-width:0;">
                   <div class="la-account-name">Guest Learner</div>
                   <div class="la-account-meta">Demo session · unsaved</div>
                 </div>
               </div>""",
            unsafe_allow_html=True,
        )
        if st.button("Sign in / Create account", width="stretch"):
            _sign_out()
            st.rerun()

    st.divider()
    st.header("Configuration")
    providers = ["groq", "openai", "google", "ollama", "offline"]
    default_provider = os.getenv("LLM_PROVIDER", "groq").lower()
    provider = st.selectbox(
        "LLM provider",
        providers,
        index=providers.index(default_provider) if default_provider in providers else 0,
        help="'offline' uses deterministic, evidence-based generators (no API key needed).",
    )
    settings = Settings()
    settings.llm_provider = provider
    model = st.text_input(
        "Model",
        value=settings.default_model() if provider != "offline" else "",
        disabled=provider == "offline",
    )
    settings.llm_model = model
    if provider in KEY_ENV:
        key_name = KEY_ENV[provider]
        if os.getenv(key_name):
            st.caption(f"{key_name} is configured via environment or deployment secrets.")
        else:
            st.info(f"{key_name} is not configured. Offline fallback remains available.")

    st.divider()
    st.subheader("Course material")
    source = st.radio("Source", ["Sample ML notes", "Upload my files"], horizontal=True)
    uploads = (
        st.file_uploader("PDF / DOCX / TXT / MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
        if source == "Upload my files"
        else None
    )
    with st.expander("Retrieval settings"):
        settings.bm25_weight = st.slider("BM25 weight in fusion", 0.0, 1.0, settings.bm25_weight, 0.1)
        settings.top_k = st.slider("Chunks per topic (after rerank)", 1, 6, settings.top_k)
        settings.evidence_threshold = st.slider("Evidence sufficiency threshold", 0.0, 1.0, settings.evidence_threshold, 0.05)


@st.cache_resource(show_spinner="Indexing course material (chunking, embeddings, BM25)...")
def load_kb(folder: str, _settings: Settings, cache_key: str) -> KnowledgeBase:
    return KnowledgeBase.from_directory(Path(folder), _settings)


if source == "Upload my files":
    if not uploads:
        st.info("Upload course material in the sidebar, or switch to the sample notes.")
        st.stop()
    upload_items = [(Path(u.name.replace("\\", "/")).name, u.getvalue()) for u in uploads]
    digest = hashlib.sha256()
    for index, (filename, content) in enumerate(upload_items):
        digest.update(str(index).encode("utf-8"))
        digest.update(filename.encode("utf-8", errors="replace"))
        digest.update(hashlib.sha256(content).digest())
    upload_fingerprint = digest.hexdigest()[:20]
    folder = (
        Path(tempfile.gettempdir())
        / "curriculum_uploads"
        / ss.upload_session_id
        / upload_fingerprint
    )
    folder.mkdir(parents=True, exist_ok=True)
    for index, (filename, content) in enumerate(upload_items):
        safe_name = Path(filename.replace("\\", "/")).name or f"upload_{index}"
        (folder / f"{index:02d}_{safe_name}").write_bytes(content)
else:
    folder = settings.docs_dir

kb_key = json.dumps([str(folder), settings.bm25_weight, settings.top_k, settings.embedding_provider, settings.reranker])
try:
    kb = load_kb(str(folder), settings, kb_key)
except Exception as exc:
    st.error(f"Could not index the material: {exc}")
    st.stop()
kb.settings = settings

with st.sidebar:
    stats = kb.stats()
    st.caption(
        f"**{stats['chunks']} chunks** · {len(stats['sources'])} file(s)  \n"
        f"Embeddings: `{stats['embeddings']}`  \nReranker: `{stats['reranker']}`"
    )

# ------------------------------------------------------------------ workspace header
samples = _load_sample_profiles()
if "profile" not in ss:
    ss.profile = _default_profile(ss.auth_user["display_name"] if is_signed_in else None)

active_subject = ss.profile.get("subject", "Course Study")
active_level = ss.profile.get("level", "beginner").title()
active_budget = f"{ss.profile.get('weekly_hours', 6)}h x {ss.profile.get('duration_weeks', 4)} wks"
status_word = f"PLAN v{ss.version}" if ss.result else "READY"
account_label = ss.auth_user["display_name"] if is_signed_in else "Guest Demo"
st.markdown(
    f'<section class="la-studio-banner">'
    f'<div>'
    f'<div class="la-banner-kicker"><span class="la-banner-dot"></span>LEARNERAI STUDIO · {html.escape(active_subject.upper())} · {html.escape(status_word)}</div>'
    f'<h1 class="la-banner-title">A study plan that <em>adapts with you.</em></h1>'
    f'<p class="la-banner-sub">Diagnose skill gaps from your baseline, generate cited curricula and assignments, grade your work by rubric, and evolve your plan after every quiz.</p>'
    f'<div class="la-banner-tags">'
    f'<span class="la-banner-tag">Evidence-cited RAG</span>'
    f'<span class="la-banner-tag">Rubric auto-grading</span>'
    f'<span class="la-banner-tag">Adaptive mastery loop</span>'
    f'</div></div>'
    f'<aside class="la-banner-panel">'
    f'<div class="la-banner-panel-head"><span>ACTIVE SESSION</span><span>{html.escape(status_word)}</span></div>'
    f'<div class="la-banner-stat-list">'
    f'<div class="la-banner-stat"><span>Learner</span><strong>{html.escape(account_label)}</strong></div>'
    f'<div class="la-banner-stat"><span>Subject</span><strong>{html.escape(active_subject)}</strong></div>'
    f'<div class="la-banner-stat"><span>Baseline level</span><strong>{html.escape(active_level)}</strong></div>'
    f'<div class="la-banner-stat"><span>Study budget</span><strong>{html.escape(active_budget)}</strong></div>'
    f'</div></aside></section>',
    unsafe_allow_html=True,
)

st.markdown(
    """<div class="la-section-head">
         <div><div class="la-section-kicker">01 · LEARNER PROFILE</div>
         <h2 class="la-section-title">Set up your learning profile</h2></div>
         <div class="la-section-note">Load a sample or customize your baseline</div>
       </div>""",
    unsafe_allow_html=True,
)

with st.expander("Learner profile", expanded=ss.result is None):
    pick = st.selectbox("Start from a sample learner", ["(keep current)"] + list(samples))
    if pick != "(keep current)" and st.button("Load sample"):
        ss.profile = samples[pick]
        ss.result = None
        ss.current_plan_id = None
        st.rerun()
    p = ss.profile
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Name", p["name"])
    subject = c2.text_input("Subject", p["subject"])
    level = c3.selectbox(
        "Self-reported level",
        ["beginner", "intermediate", "advanced"],
        index=["beginner", "intermediate", "advanced"].index(p["level"]),
    )
    goal = st.text_input("Learning goal", p["goal"])
    c1, c2 = st.columns(2)
    known = c1.text_area("Known topics (one per line)", "\n".join(p["known_topics"]))
    weak = c2.text_area("Weak topics (one per line)", "\n".join(p["weak_topics"]))
    scores_df = st.data_editor(
        pd.DataFrame({"topic": list(p["quiz_scores"]), "score": list(p["quiz_scores"].values())}),
        num_rows="dynamic",
        width="stretch",
        key=f"scores{ss.version}",
    )
    c1, c2, c3 = st.columns(3)
    style = c1.selectbox(
        "Learning style",
        ["examples", "hands-on", "visual", "reading"],
        index=["examples", "hands-on", "visual", "reading"].index(p["learning_style"]),
    )
    hours = c2.number_input("Hours per week", 1, 40, p["weekly_hours"])
    weeks = c3.number_input("Duration (weeks)", 1, 12, p["duration_weeks"])

    if is_signed_in and st.button("Save profile changes"):
        updated_prof = LearnerProfile(
            name=name,
            subject=subject,
            goal=goal,
            level=level,
            learning_style=style,
            weekly_hours=int(hours),
            duration_weeks=int(weeks),
            known_topics=[t.strip() for t in known.splitlines() if t.strip()],
            weak_topics=[t.strip() for t in weak.splitlines() if t.strip()],
            quiz_scores={str(r.topic): float(r.score) for r in scores_df.dropna().itertuples() if str(r.topic).strip()},
        ).model_dump()
        ss.profile = updated_prof
        save_user_profile(settings.db_path, user_id, updated_prof)
        st.success("Profile saved to your account.")

profile = LearnerProfile(
    name=name,
    subject=subject,
    goal=goal,
    level=level,
    learning_style=style,
    weekly_hours=int(hours),
    duration_weeks=int(weeks),
    known_topics=[t.strip() for t in known.splitlines() if t.strip()],
    weak_topics=[t.strip() for t in weak.splitlines() if t.strip()],
    quiz_scores={str(r.topic): float(r.score) for r in scores_df.dropna().itertuples() if str(r.topic).strip()},
)


def generate(prof: LearnerProfile) -> None:
    llm = get_llm(settings)
    if provider != "offline" and llm is None:
        st.warning("LLM could not be created (missing package or key). Running with offline generators.")
    graph = build_graph(kb, llm, settings)
    ss.version += 1
    with st.status("Running LearnerAI workflow...", expanded=True) as status:
        def on_step(node, update):
            for t in update.get("trace", []):
                via = f" · `{t['via']}`" if "via" in t else ""
                st.write(f"**{NODE_LABELS.get(node, node)}** ({t['ms']} ms){via}  \n{t['summary']}")
        ss.result = run(graph, prof, thread_id=f"{prof.name}-v{ss.version}", on_step=on_step)
        status.update(label=f"Completed · plan v{ss.version}", state="complete", expanded=False)
    ss.profile = prof.model_dump()
    ss.graph_def = graph
    ss.history.append({
        "version": ss.version,
        "level": ss.result["analysis"]["effective_level"],
        **{f"mastery: {k}": v for k, v in prof.quiz_scores.items()},
    })
    if is_signed_in and user_id is not None:
        save_user_profile(settings.db_path, user_id, ss.profile)
        ss.current_plan_id = save_learning_plan(settings.db_path, user_id, ss.version, ss.result)


if st.button("Generate personalised learning pack", type="primary"):
    generate(profile)

res = ss.result
if not res:
    spark_svg = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v4"/><path d="M12 18v4"/><path d="m4.93 4.93 2.83 2.83"/><path d="m16.24 16.24 2.83 2.83"/><path d="M2 12h4"/><path d="M18 12h4"/><path d="m4.93 19.07 2.83-2.83"/><path d="m16.24 7.76 2.83-2.83"/></svg>'
    st.markdown(
        f'<div class="la-empty"><div class="la-empty-icon">{spark_svg}</div>'
        f'<div><p class="la-empty-title">Ready to build your next study plan</p>'
        f'<p class="la-empty-copy">Confirm your profile above and click <strong>Generate personalised learning pack</strong> — or reload a previously saved plan from your record below.</p></div></div>',
        unsafe_allow_html=True,
    )
    if is_signed_in and user_id is not None:
        _render_progress_dashboard(user_id, settings.db_path)
    st.stop()

# ------------------------------------------------------------------ results
review = res["review"]
analysis = res["analysis"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Plan version", f"v{ss.version}")
m2.metric("Effective level", analysis["effective_level"].title())
m3.metric("Modules", len(res["curriculum"]["modules"]))
m4.metric("Quality score", f"{review['score']:.0%}", "approved" if review["approved"] else "needs review")

_render_attention_section(analysis)

st.markdown(
    '<div class="la-section-head"><div><div class="la-section-kicker">02 · STUDY WORKSPACE</div>'
    '<h2 class="la-section-title">Explore your learning pack</h2></div>'
    '<div class="la-section-note">Diagnosis · curriculum · assignments · quizzes</div></div>',
    unsafe_allow_html=True,
)
VIEWS = [
    "Diagnosis",
    "Curriculum",
    "Explanations",
    "Assignments",
    "Quiz & adapt",
    "Progress & History",
    "Evidence",
    "Agent trace",
    "Export",
]
# a keyed radio keeps the selected view across reruns, e.g. after submitting a quiz or assignment
view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
st.divider()

if view == VIEWS[0]:
    gaps = pd.DataFrame(analysis["skill_gaps"])
    st.subheader("Skill gap diagnosis")
    st.bar_chart(gaps.set_index("topic")["mastery"], horizontal=True)
    st.dataframe(gaps, width="stretch", hide_index=True)
    st.markdown(f"**Strengths:** {', '.join(analysis['strengths']) or 'None recorded yet'}")
    st.markdown(
        f'<div class="la-callout"><div class="la-callout-label">Recommended strategy</div>'
        f'<div class="la-callout-body">{html.escape(analysis["learning_strategy"])}</div></div>',
        unsafe_allow_html=True,
    )

if view == VIEWS[1]:
    cur = res["curriculum"]
    st.subheader(cur["title"])
    st.write(cur["overview"])
    completed_set = (
        get_completed_modules(settings.db_path, user_id, ss.current_plan_id)
        if is_signed_in and user_id is not None and ss.current_plan_id is not None
        else set()
    )
    if is_signed_in and ss.current_plan_id is not None and cur["modules"]:
        done_count = sum(1 for m in cur["modules"] if m["title"] in completed_set)
        st.progress(done_count / len(cur["modules"]), text=f"Module completion: {done_count} / {len(cur['modules'])}")

    for m_idx, m in enumerate(cur["modules"]):
        is_done = m["title"] in completed_set
        with st.container(border=True):
            head_col, check_col = st.columns([4.5, 1.2], vertical_alignment="center")
            status_html = (
                '<span class="la-badge-done">Completed</span>'
                if is_done
                else '<span class="la-badge-active">Active</span>'
            )
            prereq = f" · after: {', '.join(m['prerequisites'])}" if m["prerequisites"] else ""
            meta_txt = f"{m['topic']} · {m['difficulty']} · {m['estimated_hours']} h · sources: {', '.join(m['sources']) or '-'}{prereq}"
            head_col.markdown(
                f'<div class="la-mod-meta"><span class="la-mod-num">{m_idx + 1:02d}</span>'
                f'<span class="la-mod-caption">{html.escape(meta_txt)}</span>{status_html}</div>',
                unsafe_allow_html=True,
            )
            head_col.markdown(f"### {m['title']}")
            if is_signed_in and user_id is not None and ss.current_plan_id is not None:
                toggled = check_col.checkbox(
                    "Completed",
                    value=is_done,
                    key=f"mod_done_{ss.current_plan_id}_{m_idx}",
                )
                if toggled != is_done:
                    set_module_completed(settings.db_path, user_id, ss.current_plan_id, m["title"], toggled)
                    st.rerun()
            st.markdown("**Objectives**\n" + "\n".join(f"- {o}" for o in m["objectives"]))
            if m["activities"]:
                st.markdown("**Activities**\n" + "\n".join(f"- {a}" for a in m["activities"]))

if view == VIEWS[2]:
    for e in res["explanations"]:
        with st.expander(e["module_title"], expanded=False):
            st.write(e["explanation"])
            if e["analogy"]:
                st.markdown(
                    f'<div class="la-callout"><div class="la-callout-label">Intuition &amp; analogy</div>'
                    f'<div class="la-callout-body">{html.escape(e["analogy"])}</div></div>',
                    unsafe_allow_html=True,
                )
            if e["worked_example"]:
                st.markdown(
                    f'<div class="la-callout"><div class="la-callout-label">Worked example</div>'
                    f'<div class="la-callout-body">{html.escape(e["worked_example"])}</div></div>',
                    unsafe_allow_html=True,
                )
            if e["key_points"]:
                st.markdown("**Key points**\n" + "\n".join(f"- {k}" for k in e["key_points"]))
            if e["common_mistakes"]:
                pitfalls = "<br/>".join(f"• {html.escape(k)}" for k in e["common_mistakes"])
                st.markdown(
                    f'<div class="la-callout la-callout-amber"><div class="la-callout-label">Common pitfalls</div>'
                    f'<div class="la-callout-body">{pitfalls}</div></div>',
                    unsafe_allow_html=True,
                )
            st.caption(f"Citations: {', '.join(e['citations']) or 'none'}")

if view == VIEWS[3]:
    module_topic_by_title = {m["title"]: m["topic"] for m in res["curriculum"]["modules"]}
    saved_subs = {}
    if is_signed_in and user_id is not None and ss.current_plan_id is not None:
        for sub in list_assignment_submissions(settings.db_path, user_id, ss.current_plan_id):
            saved_subs.setdefault(sub["module_title"], sub)

    for idx, a in enumerate(res["assignments"]):
        topic = module_topic_by_title.get(a["module_title"], "")
        grade_key = (ss.version, a["module_title"])
        latest_grade = ss.assignment_grades.get(grade_key) or saved_subs.get(a["module_title"])
        status_badge = f" · Scored {latest_grade['percentage']:.0f}%" if latest_grade else ""
        with st.expander(f"{a['title']} · {a['kind']} · {a['difficulty']}{status_badge}"):
            st.caption(a["module_title"])
            st.write(a["task"])
            st.markdown("**Deliverables**\n" + "\n".join(f"- {d}" for d in a["deliverables"]))
            if a["rubric"]:
                st.table(pd.DataFrame(a["rubric"]))
            if a["hints"]:
                st.caption("Hints: " + " / ".join(a["hints"]))

            st.divider()
            st.markdown("**Submit your work for rubric auto-grading**")
            uploaded_work = st.file_uploader(
                "Optional: upload solution (.txt, .md, .py)",
                type=["txt", "md", "py"],
                key=f"asg_file_{ss.version}_{idx}",
            )
            default_sub = ""
            if uploaded_work is not None:
                default_sub = uploaded_work.getvalue().decode("utf-8", errors="replace")
            elif latest_grade and "submission_text" in latest_grade:
                default_sub = latest_grade["submission_text"]

            sub_text = st.text_area(
                "Your solution / explanation",
                value=default_sub,
                height=160,
                placeholder="Write your solution, worked example, or code explanation here...",
                key=f"asg_text_{ss.version}_{idx}",
            )
            if st.button("Grade my submission", key=f"grade_btn_{ss.version}_{idx}", type="primary"):
                with st.spinner("Evaluating against the marking rubric..."):
                    llm_grader = get_llm(settings)
                    ev = grade_assignment(
                        llm_grader,
                        a,
                        sub_text,
                        res.get("evidence", {}),
                        level=analysis["effective_level"],
                    )
                ev["submission_text"] = sub_text
                ss.assignment_grades[grade_key] = ev
                if is_signed_in and user_id is not None:
                    save_assignment_submission(
                        settings.db_path,
                        user_id,
                        ss.current_plan_id,
                        a["module_title"],
                        a["title"],
                        topic or a["module_title"],
                        sub_text,
                        ev,
                    )
                st.rerun()

            if latest_grade:
                normalized_ev = {
                    "criterion_scores": latest_grade["criterion_scores"],
                    "total_marks": latest_grade.get("total_marks", latest_grade.get("score", 0.0)),
                    "max_marks": latest_grade["max_marks"],
                    "percentage": latest_grade["percentage"],
                    "overall_feedback": latest_grade.get("overall_feedback", latest_grade.get("feedback", "")),
                    "strengths": latest_grade.get("strengths", []),
                    "improvements": latest_grade.get("improvements", []),
                    "via": latest_grade.get("via", latest_grade.get("graded_via", "fallback")),
                }
                _render_evaluation_card(normalized_ev, topic, idx, generate)

if view == VIEWS[4]:
    st.write("Take the quiz. Your answers update the learner model and the next plan adapts to them.")
    with st.form(f"quiz{ss.version}"):
        answers = {}
        for i, q in enumerate(res["assessment"]):
            st.markdown(f"**Q{i + 1}. {q['question']}**  \n_{q['topic']} · {q['bloom_level']}_")
            choice = st.radio("Answer", q["options"], index=None, key=f"q{ss.version}-{i}", label_visibility="collapsed")
            if choice is not None:
                answers[i] = q["options"].index(choice)
        submitted = st.form_submit_button("Submit answers", type="primary")
    if submitted:
        graded = grade_quiz(res["assessment"], answers)
        ss.graded = graded
        if is_signed_in and user_id is not None:
            save_quiz_attempt(
                settings.db_path,
                user_id,
                ss.current_plan_id,
                ss.version,
                graded["score"],
                graded["topic_scores"],
            )
        st.metric("Score", f"{graded['score']:.0f}%")
        st.dataframe(
            pd.DataFrame([{"topic": t, "quiz score": s} for t, s in graded["topic_scores"].items()]),
            hide_index=True,
        )
        for i, f in enumerate(graded["feedback"], 1):
            (st.success if f["correct"] else st.error)(
                f"Q{i}: {'correct' if f['correct'] else 'answer: ' + f['answer']}. {f['explanation']}"
            )
    if ss.get("graded"):
        new_profile = update_profile(LearnerProfile.model_validate(ss.profile), ss.graded["topic_scores"])
        preview_topics, preview_monitor = preview_attention_from_quiz(
            new_profile,
            ss.graded["topic_scores"],
            analysis.get("skill_gaps"),
        )
        st.subheader("Topics needing more attention after this quiz")
        if preview_topics:
            _render_attention_cards(preview_topics, preview_monitor)
            st.caption("Preview based on your updated learner mastery. Click 'Adapt' below to regenerate your curriculum around these priorities.")
        else:
            st.success("All assessed topics currently meet mastery targets. Click 'Adapt' below to advance your curriculum.")
        with st.expander("Updated learner model"):
            st.json(new_profile.model_dump())
        if st.button("Adapt: regenerate plan from my quiz results", type="primary"):
            ss.graded = None
            generate(new_profile)
            st.rerun()
    if len(ss.history) > 1:
        st.subheader("Progress across plan versions")
        st.dataframe(pd.DataFrame(ss.history), hide_index=True)

if view == VIEWS[5]:
    if is_signed_in and user_id is not None:
        _render_progress_dashboard(user_id, settings.db_path)
    else:
        st.info("You are currently in Guest demo mode. Sign in or create an account from the sidebar to save plans, quiz scores, and graded assignments.")
        if ss.history:
            st.subheader("Current session plan history")
            st.dataframe(pd.DataFrame(ss.history), width="stretch", hide_index=True)

if view == VIEWS[6]:
    st.write(
        "Chunks retrieved per topic. `bm25_rank` / `vector_rank` show where each retriever ranked the chunk "
        "before Reciprocal Rank Fusion; `rerank_score` is the cross-encoder relevance used for the final order."
    )
    for topic, chunks in res["evidence"].items():
        score = res["evidence_scores"].get(topic, 0)
        tag = "Strong" if score >= settings.evidence_threshold else "Weak"
        with st.expander(f"[{tag}] {topic} · query: {res['queries'][topic]!r} · best score {score:.2f}"):
            st.dataframe(
                pd.DataFrame(chunks)[["source", "bm25_rank", "vector_rank", "rrf_score", "rerank_score", "text"]],
                width="stretch",
                hide_index=True,
            )
    st.subheader("Citation index")
    st.dataframe(
        pd.DataFrame([
            {"id": k, "source": v["source"], "chunk": v["chunk_id"]}
            for k, v in number_evidence(res["evidence"]).items()
        ]),
        hide_index=True,
    )

if view == VIEWS[7]:
    st.dataframe(pd.DataFrame(res["trace"]), width="stretch", hide_index=True)
    st.markdown("**Review checks**")
    st.json({"checks": review["checks"], "issues": review["issues"], "repairs": review["repairs"]})
    if ss.get("graph_def") is not None:
        g = ss.graph_def.get_graph()
        dot = ["digraph G { rankdir=TB; node [shape=box, style=rounded, fontname=Helvetica];"]
        for e in g.edges:
            style = ' [style=dashed, label="conditional"]' if e.conditional else ""
            dot.append(f'"{e.source}" -> "{e.target}"{style};')
        dot.append("}")
        st.markdown("**Workflow graph (LangGraph)**")
        st.graphviz_chart("\n".join(dot))

if view == VIEWS[8]:
    md = to_markdown(res)
    st.download_button("Download learning pack (Markdown)", md, file_name=f"{res['profile']['name']}_learning_pack.md")
    st.download_button(
        "Download raw result (JSON)",
        json.dumps(res, indent=2, default=str),
        file_name=f"{res['profile']['name']}_result.json",
    )
    st.markdown(md)
