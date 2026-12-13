"""Streamlit UI for the AI-Powered Adaptive Curriculum & Assignment Generator.

    streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from curriculum_agent import KnowledgeBase, LearnerProfile, Settings, build_graph, get_llm, grade_quiz, run, update_profile
from curriculum_agent.export import to_markdown
from curriculum_agent.state import number_evidence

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

st.set_page_config(page_title="Adaptive Curriculum Generator", page_icon="🎓", layout="wide")

# Load the local Agentic Pro theme (safe to omit the CSS file when running unstyled).
_THEME_PATH = ROOT / "assets" / "theme.css"
if _THEME_PATH.is_file():
    st.markdown(f"<style>{_THEME_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# Streamlit Community Cloud secrets are copied into environment variables so the
# existing Settings / LLM factory can use the same configuration locally and online.
_SECRET_ENV_VARS = (
    "LLM_PROVIDER", "LLM_MODEL", "GROQ_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY",
    "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "RERANKER", "RERANKER_MODEL",
    "TOP_K", "BM25_WEIGHT", "EVIDENCE_THRESHOLD", "MAX_RETRIEVAL_ATTEMPTS", "MAX_REVISIONS",
)
for _secret_name in _SECRET_ENV_VARS:
    try:
        _secret_value = st.secrets.get(_secret_name)
    except Exception:
        # st.secrets raises when no secrets.toml / cloud secrets are configured.
        _secret_value = None
    if _secret_value is not None and str(_secret_value).strip():
        os.environ[_secret_name] = str(_secret_value).strip()

ss = st.session_state
ss.setdefault("upload_session_id", uuid.uuid4().hex)
ss.setdefault("result", None)
ss.setdefault("version", 0)
ss.setdefault("history", [])  # list of (version, profile dict, quiz score)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(
        """<div class="ap-brand">
             <div class="ap-brand-mark">A</div>
             <div><div class="ap-brand-name">Agentic Pro</div>
             <div class="ap-brand-sub">Adaptive learning studio</div></div>
           </div>""",
        unsafe_allow_html=True,
    )
    st.header("⚙️ Configuration")
    providers = ["groq", "openai", "google", "ollama", "offline"]
    default_provider = os.getenv("LLM_PROVIDER", "groq").lower()
    provider = st.selectbox("LLM provider", providers,
                            index=providers.index(default_provider) if default_provider in providers else 0,
                            help="'offline' uses deterministic, evidence-based generators (no API key needed).")
    settings = Settings()
    settings.llm_provider = provider
    model = st.text_input("Model", value=settings.default_model() if provider != "offline" else "", disabled=provider == "offline")
    settings.llm_model = model
    if provider in KEY_ENV:
        key_name = KEY_ENV[provider]
        if os.getenv(key_name):
            st.caption(f"{key_name} is configured through your local environment or deployment secrets.")
        else:
            st.info(f"{key_name} is not configured. Add it to your local .env or deployment secrets. Offline fallback remains available.")

    st.divider()
    st.subheader("📚 Course material")
    source = st.radio("Source", ["Sample ML notes", "Upload my files"], horizontal=True)
    uploads = st.file_uploader("PDF / DOCX / TXT / MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True) \
        if source == "Upload my files" else None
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
    # Keep uploaded files isolated per Streamlit session and distinguish uploads
    # by content, not just filename. This also prevents stale cached indexes when
    # a user replaces a document but keeps the same filename.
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
kb.settings = settings  # apply slider changes without re-embedding

with st.sidebar:
    stats = kb.stats()
    st.caption(f"**{stats['chunks']} chunks** from {len(stats['sources'])} file(s)  \n"
               f"Embeddings: `{stats['embeddings']}`  \nReranker: `{stats['reranker']}`")

# ------------------------------------------------------------------ header + profile
st.markdown(
    """<section class="ap-hero">
         <div class="ap-hero-main">
           <div class="ap-kicker"><span class="ap-kicker-dot"></span> AGENTIC PRO &nbsp; / &nbsp; AI LEARNING STUDIO</div>
           <h1>A learning path that <em>grows with you.</em></h1>
           <p class="ap-hero-copy">Bring your course material and learning goals. Agentic Pro builds an evidence-grounded curriculum,
           creates focused explanations and assignments, then adapts the next plan using your quiz performance.</p>
           <div class="ap-hero-tags">
             <span class="ap-hero-tag">Personalized curriculum</span>
             <span class="ap-hero-tag">Hybrid RAG</span>
             <span class="ap-hero-tag">Multi-agent workflow</span>
           </div>
         </div>
         <aside class="ap-hero-panel">
           <div class="ap-panel-top"><span class="ap-panel-title">Your adaptive learning loop</span><span class="ap-panel-live">SYSTEM FLOW</span></div>
           <div class="ap-flow">
             <div class="ap-flow-step"><span class="ap-flow-no">01</span><div>Understand the learner<span class="ap-flow-caption">Goals · level · skill gaps</span></div></div>
             <div class="ap-flow-line"></div>
             <div class="ap-flow-step"><span class="ap-flow-no">02</span><div>Retrieve trusted context<span class="ap-flow-caption">BM25 · vectors · reranking</span></div></div>
             <div class="ap-flow-line"></div>
             <div class="ap-flow-step"><span class="ap-flow-no">03</span><div>Build the learning pack<span class="ap-flow-caption">Plan · explain · practise</span></div></div>
             <div class="ap-flow-line"></div>
             <div class="ap-flow-step"><span class="ap-flow-no">04</span><div>Adapt from performance<span class="ap-flow-caption">Quiz · mastery · next version</span></div></div>
           </div>
         </aside>
       </section>""",
    unsafe_allow_html=True,
)

samples = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(PROFILES.glob("*.json"))}
if "profile" not in ss:
    ss.profile = samples.get("beginner_riya") or next(iter(samples.values()))

st.markdown(
    """<div class="ap-section-head ap-profile-heading">
         <div><div class="ap-section-kicker">STEP 01 &nbsp; / &nbsp; GET STARTED</div>
         <div class="ap-section-title">Set up your learning profile</div></div>
         <div class="ap-section-note">Start with a sample or tailor it to your goals</div>
       </div>""",
    unsafe_allow_html=True,
)

with st.expander("👤 Learner profile", expanded=ss.result is None):
    pick = st.selectbox("Start from a sample learner", ["(keep current)"] + list(samples))
    if pick != "(keep current)" and st.button("Load sample"):
        ss.profile = samples[pick]
        ss.result = None
        st.rerun()
    p = ss.profile
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Name", p["name"])
    subject = c2.text_input("Subject", p["subject"])
    level = c3.selectbox("Self-reported level", ["beginner", "intermediate", "advanced"],
                         index=["beginner", "intermediate", "advanced"].index(p["level"]))
    goal = st.text_input("Learning goal", p["goal"])
    c1, c2 = st.columns(2)
    known = c1.text_area("Known topics (one per line)", "\n".join(p["known_topics"]))
    weak = c2.text_area("Weak topics (one per line)", "\n".join(p["weak_topics"]))
    scores_df = st.data_editor(pd.DataFrame({"topic": list(p["quiz_scores"]), "score": list(p["quiz_scores"].values())}),
                               num_rows="dynamic", width="stretch", key=f"scores{ss.version}")
    c1, c2, c3 = st.columns(3)
    style = c1.selectbox("Learning style", ["examples", "hands-on", "visual", "reading"],
                         index=["examples", "hands-on", "visual", "reading"].index(p["learning_style"]))
    hours = c2.number_input("Hours per week", 1, 40, p["weekly_hours"])
    weeks = c3.number_input("Duration (weeks)", 1, 12, p["duration_weeks"])

profile = LearnerProfile(
    name=name, subject=subject, goal=goal, level=level, learning_style=style,
    weekly_hours=int(hours), duration_weeks=int(weeks),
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
    with st.status("Running the agent workflow...", expanded=True) as status:
        def on_step(node, update):
            for t in update.get("trace", []):
                via = f" · `{t['via']}`" if "via" in t else ""
                st.write(f"✅ **{NODE_LABELS.get(node, node)}** ({t['ms']} ms){via}  \n{t['summary']}")
        ss.result = run(graph, prof, thread_id=f"{prof.name}-v{ss.version}", on_step=on_step)
        status.update(label=f"Done · plan v{ss.version}", state="complete", expanded=False)
    ss.profile = prof.model_dump()
    ss.graph_def = graph
    ss.history.append({"version": ss.version, "level": ss.result["analysis"]["effective_level"],
                       **{f"mastery: {k}": v for k, v in prof.quiz_scores.items()}})


if st.button("🚀 Generate personalised learning pack", type="primary"):
    generate(profile)

res = ss.result
if not res:
    st.markdown(
        """<div class="ap-empty">
             <div class="ap-empty-icon">✦</div>
             <div><p class="ap-empty-title">Your workspace is ready for its first learning plan</p>
             <p class="ap-empty-copy">Choose a learner profile, add your course material and generate a learning pack.
             Your diagnosis, curriculum, explanations, assignments and evidence will appear here.</p></div>
           </div>""",
        unsafe_allow_html=True,
    )
    st.stop()

# ------------------------------------------------------------------ results
review = res["review"]
analysis = res["analysis"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Plan version", f"v{ss.version}")
m2.metric("Effective level", analysis["effective_level"])
m3.metric("Modules", len(res["curriculum"]["modules"]))
m4.metric("Quality score", f"{review['score']:.0%}", "approved" if review["approved"] else "has issues")

st.markdown('<div class="ap-section-head"><div><div class="ap-section-kicker">YOUR GENERATED CONTENT</div><div class="ap-section-title">Explore your learning pack</div></div><div class="ap-section-note">Diagnosis · learning · assessment · evidence</div></div>', unsafe_allow_html=True)
VIEWS = ["🩺 Diagnosis", "🗺️ Curriculum", "💡 Explanations", "📝 Assignments", "✅ Quiz & adapt",
         "🔎 Evidence", "🧭 Agent trace", "⬇️ Export"]
# a keyed radio (instead of st.tabs) keeps the selected view across reruns, e.g. after submitting the quiz
view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
st.divider()

if view == VIEWS[0]:
    gaps = pd.DataFrame(analysis["skill_gaps"])
    st.subheader("Skill gaps")
    st.bar_chart(gaps.set_index("topic")["mastery"], horizontal=True)
    st.dataframe(gaps, width="stretch", hide_index=True)
    st.markdown(f"**Strengths:** {', '.join(analysis['strengths']) or '-'}")
    st.info(analysis["learning_strategy"])

if view == VIEWS[1]:
    cur = res["curriculum"]
    st.subheader(cur["title"])
    st.write(cur["overview"])
    for m in cur["modules"]:
        with st.container(border=True):
            st.markdown(f"#### {m['title']}")
            st.caption(f"Topic: {m['topic']} · {m['difficulty']} · {m['estimated_hours']} h · "
                       f"sources: {', '.join(m['sources']) or '-'}"
                       + (f" · after: {', '.join(m['prerequisites'])}" if m["prerequisites"] else ""))
            st.markdown("**Objectives**\n" + "\n".join(f"- {o}" for o in m["objectives"]))
            if m["activities"]:
                st.markdown("**Activities**\n" + "\n".join(f"- {a}" for a in m["activities"]))

if view == VIEWS[2]:
    for e in res["explanations"]:
        with st.expander(e["module_title"], expanded=False):
            st.write(e["explanation"])
            if e["analogy"]:
                st.info(f"**Analogy:** {e['analogy']}")
            if e["worked_example"]:
                st.success(f"**Worked example:** {e['worked_example']}")
            if e["key_points"]:
                st.markdown("**Key points**\n" + "\n".join(f"- {k}" for k in e["key_points"]))
            if e["common_mistakes"]:
                st.warning("**Common mistakes**\n" + "\n".join(f"- {k}" for k in e["common_mistakes"]))
            st.caption(f"Citations: {', '.join(e['citations']) or 'none'}")

if view == VIEWS[3]:
    for a in res["assignments"]:
        with st.expander(f"{a['title']} · {a['kind']} · {a['difficulty']}"):
            st.caption(a["module_title"])
            st.write(a["task"])
            st.markdown("**Deliverables**\n" + "\n".join(f"- {d}" for d in a["deliverables"]))
            if a["rubric"]:
                st.table(pd.DataFrame(a["rubric"]))
            if a["hints"]:
                st.caption("Hints: " + " / ".join(a["hints"]))

if view == VIEWS[4]:
    st.write("Take the quiz. Your answers update the learner model and the next plan adapts to them.")
    with st.form(f"quiz{ss.version}"):
        answers = {}
        for i, q in enumerate(res["assessment"]):
            st.markdown(f"**Q{i + 1}. {q['question']}**  \n_{q['topic']} · {q['bloom_level']}_")
            choice = st.radio("Answer", q["options"], index=None, key=f"q{ss.version}-{i}", label_visibility="collapsed")
            if choice is not None:
                answers[i] = q["options"].index(choice)
        submitted = st.form_submit_button("Submit answers")
    if submitted:
        graded = grade_quiz(res["assessment"], answers)
        ss.graded = graded
        st.metric("Score", f"{graded['score']:.0f}%")
        st.dataframe(pd.DataFrame([{"topic": t, "quiz score": s} for t, s in graded["topic_scores"].items()]),
                     hide_index=True)
        for i, f in enumerate(graded["feedback"], 1):
            (st.success if f["correct"] else st.error)(f"Q{i}: {'correct' if f['correct'] else 'answer: ' + f['answer']}. {f['explanation']}")
    if ss.get("graded"):
        new_profile = update_profile(LearnerProfile.model_validate(ss.profile), ss.graded["topic_scores"])
        with st.expander("Updated learner model"):
            st.json(new_profile.model_dump())
        if st.button("🔁 Adapt: regenerate plan from my quiz results", type="primary"):
            ss.graded = None
            generate(new_profile)
            st.rerun()
    if len(ss.history) > 1:
        st.subheader("Progress across plan versions")
        st.dataframe(pd.DataFrame(ss.history), hide_index=True)

if view == VIEWS[5]:
    st.write("Chunks retrieved per topic. `bm25_rank` / `vector_rank` show where each retriever ranked the chunk "
             "before Reciprocal Rank Fusion; `rerank_score` is the cross-encoder relevance used for the final order.")
    for topic, chunks in res["evidence"].items():
        score = res["evidence_scores"].get(topic, 0)
        flag = "🟢" if score >= settings.evidence_threshold else "🟠 weak"
        with st.expander(f"{flag} {topic} · query: {res['queries'][topic]!r} · best score {score:.2f}"):
            st.dataframe(pd.DataFrame(chunks)[["source", "bm25_rank", "vector_rank", "rrf_score", "rerank_score", "text"]],
                         width="stretch", hide_index=True)
    st.subheader("Citation index")
    st.dataframe(pd.DataFrame([{"id": k, "source": v["source"], "chunk": v["chunk_id"]}
                               for k, v in number_evidence(res["evidence"]).items()]), hide_index=True)

if view == VIEWS[6]:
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

if view == VIEWS[7]:
    md = to_markdown(res)
    st.download_button("Download learning pack (Markdown)", md, file_name=f"{res['profile']['name']}_learning_pack.md")
    st.download_button("Download raw result (JSON)", json.dumps(res, indent=2, default=str),
                       file_name=f"{res['profile']['name']}_result.json")
    st.markdown(md)
