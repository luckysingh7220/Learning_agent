from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path.cwd()
APP = ROOT / "app.py"
ASSETS = ROOT / "assets"
CSS_PATH = ASSETS / "theme.css"

CSS = r'''/* Agentic Pro UI v2 — editorial learning studio */
:root {
  --ap-ink: #17213a;
  --ap-muted: #72809a;
  --ap-line: #e6eaf2;
  --ap-purple: #625bf6;
  --ap-cyan: #39c6c9;
  --ap-canvas: #f4f6fb;
}

.stApp {
  color: var(--ap-ink);
  background:
    radial-gradient(ellipse at 78% 0%, rgba(99, 91, 246, .075), transparent 30rem),
    linear-gradient(180deg, #f8f9fd 0%, #f2f5fa 100%);
}
[data-testid="stHeader"] { background: rgba(248,249,253,.84); }
.block-container { max-width: 1460px; padding: 1.55rem 2.2rem 4rem; }
h1,h2,h3,h4 { color: var(--ap-ink); letter-spacing: -.035em; }
p,li,label { color: #53617b; }

/* Sidebar: dark control rail */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #121a31 0%, #17213b 58%, #1b2745 100%);
  border-right: 1px solid rgba(255,255,255,.07);
}
[data-testid="stSidebar"] > div:first-child { padding: 1.2rem .95rem 1.6rem; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #e7ebf7 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #b7c2db !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #aab6d0 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(226,232,255,.13); }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
  color: #f5f7ff !important;
  background: #202d4b !important;
  border-color: rgba(210,220,245,.2) !important;
  border-radius: 10px !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #d8def0; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color: #dce4f7 !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] {
  border: 1px solid rgba(210,220,245,.17);
  background: rgba(255,255,255,.055);
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary { color: #eef2ff !important; }
[data-testid="stSidebar"] .stButton > button {
  color: #f7f8ff !important;
  border-color: rgba(210,220,245,.2) !important;
  background: #253352 !important;
}
.ap-brand {
  display:flex; align-items:center; gap:.78rem;
  padding:.92rem .82rem; margin:0 0 1.35rem;
  border:1px solid rgba(222,230,255,.12); border-radius:16px;
  background:linear-gradient(135deg, rgba(115,108,255,.2), rgba(57,198,201,.075));
}
.ap-brand-mark {
  display:grid; place-items:center; width:42px; height:42px; flex:0 0 42px;
  border-radius:13px; color:#fff; font-size:1.18rem; font-weight:850;
  background:linear-gradient(145deg,#817bff,#5149db 65%,#2a9fae);
  box-shadow:0 8px 22px rgba(88,82,235,.32);
}
.ap-brand-name { color:#fff; font-size:1.02rem; line-height:1.1; font-weight:850; letter-spacing:-.025em; }
.ap-brand-sub { margin-top:.25rem; color:#aebbe0; font-size:.64rem; font-weight:750; letter-spacing:.13em; text-transform:uppercase; }
.ap-sidebar-note {
  padding:.75rem .8rem; margin-top:.95rem; border:1px solid rgba(222,230,255,.11);
  border-radius:12px; background:rgba(255,255,255,.045);
}
.ap-sidebar-note strong { display:block; color:#f0f3ff; font-size:.75rem; letter-spacing:.04em; }
.ap-sidebar-note span { display:block; margin-top:.23rem; color:#aebbd2; font-size:.68rem; line-height:1.45; }

/* Main hero */
.ap-hero {
  position:relative; display:grid; grid-template-columns:minmax(0,1.45fr) minmax(245px,.72fr);
  gap:1.4rem; align-items:stretch; overflow:hidden;
  padding:1.85rem 1.9rem; margin:.15rem 0 1.15rem;
  border:1px solid rgba(255,255,255,.12); border-radius:24px;
  color:#fff;
  background:
    radial-gradient(circle at 78% 5%, rgba(125,119,255,.34), transparent 18rem),
    radial-gradient(circle at 20% 120%, rgba(48,198,201,.17), transparent 19rem),
    linear-gradient(116deg,#121c37 0%,#202c56 53%,#37368a 100%);
  box-shadow:0 18px 46px rgba(26,37,78,.15);
}
.ap-hero::before {
  content:""; position:absolute; width:340px; height:340px; right:20%; top:-265px;
  border:1px solid rgba(255,255,255,.08); border-radius:50%;
  box-shadow:0 0 0 34px rgba(255,255,255,.018),0 0 0 68px rgba(255,255,255,.014);
  pointer-events:none;
}
.ap-hero-main,.ap-hero-panel { position:relative; z-index:1; }
.ap-kicker {
  display:inline-flex; align-items:center; gap:.48rem; color:#c6ccff;
  font-size:.66rem; font-weight:850; letter-spacing:.17em; text-transform:uppercase;
}
.ap-kicker-dot { width:7px; height:7px; border-radius:50%; background:#54d4cb; box-shadow:0 0 0 4px rgba(84,212,203,.13); }
.ap-hero h1 {
  max-width:730px; margin:.8rem 0 .65rem; color:#fff;
  font-size:clamp(1.85rem,3.4vw,2.7rem); font-weight:850;
  line-height:1.08; letter-spacing:-.052em;
}
.ap-hero h1 em { color:#a8afff; font-style:normal; }
.ap-hero-copy { max-width:690px; margin:0; color:#d0d8ef; font-size:.91rem; line-height:1.72; }
.ap-hero-tags { display:flex; flex-wrap:wrap; gap:.48rem; margin-top:1.18rem; }
.ap-hero-tag {
  display:inline-flex; align-items:center; padding:.37rem .68rem;
  border:1px solid rgba(224,230,255,.17); border-radius:999px;
  color:#e9edff; background:rgba(255,255,255,.075); font-size:.67rem; font-weight:700;
}
.ap-hero-panel {
  align-self:stretch; padding:1.05rem 1.1rem;
  border:1px solid rgba(231,237,255,.16); border-radius:17px;
  background:linear-gradient(145deg,rgba(255,255,255,.105),rgba(255,255,255,.045));
  backdrop-filter:blur(8px);
}
.ap-panel-top { display:flex; align-items:center; justify-content:space-between; gap:.5rem; margin-bottom:.95rem; }
.ap-panel-title { color:#edf0ff; font-size:.66rem; font-weight:850; letter-spacing:.13em; text-transform:uppercase; }
.ap-panel-live { padding:.24rem .48rem; border:1px solid rgba(83,220,193,.24); border-radius:99px; color:#84ead7; background:rgba(39,190,162,.1); font-size:.58rem; font-weight:850; letter-spacing:.08em; }
.ap-flow { display:grid; gap:.57rem; }
.ap-flow-step { display:grid; grid-template-columns:27px 1fr; gap:.62rem; align-items:center; color:#ecf0ff; font-size:.76rem; font-weight:700; }
.ap-flow-no { display:grid; place-items:center; width:25px; height:25px; border:1px solid rgba(198,205,255,.2); border-radius:8px; color:#b9c0ff; background:rgba(117,113,255,.15); font-size:.65rem; font-weight:850; }
.ap-flow-caption { display:block; margin-top:.12rem; color:#aebbd7; font-size:.62rem; font-weight:500; }
.ap-flow-line { width:1px; height:8px; margin:-.48rem 0 -.48rem 12px; background:linear-gradient(#777bcd,rgba(119,123,205,.12)); }

/* Page sections and cards */
.ap-section-head { display:flex; justify-content:space-between; align-items:end; gap:1rem; margin:1.25rem 0 .8rem; }
.ap-section-kicker { margin:0 0 .24rem; color:#6a63e9; font-size:.64rem; font-weight:850; letter-spacing:.16em; text-transform:uppercase; }
.ap-section-title { margin:0; color:#1a2541; font-size:1.22rem; font-weight:850; letter-spacing:-.035em; }
.ap-section-note { color:#8490a5; font-size:.71rem; }
.ap-empty {
  display:grid; grid-template-columns:48px 1fr; gap:.9rem; align-items:start;
  padding:1.05rem 1.12rem; margin:.25rem 0 1.1rem;
  border:1px solid #e4e9f2; border-radius:16px; background:#fff;
  box-shadow:0 7px 24px rgba(28,42,81,.035);
}
.ap-empty-icon { display:grid; place-items:center; width:44px; height:44px; border-radius:13px; color:#5e57e9; background:#f0efff; font-size:1.23rem; }
.ap-empty-title { margin:0 0 .2rem; color:#1a2541; font-size:.93rem; font-weight:850; }
.ap-empty-copy { margin:0; color:#75819a; font-size:.79rem; line-height:1.6; }

/* Metrics */
[data-testid="stMetric"] {
  min-height:104px; padding:.92rem 1rem;
  border:1px solid #e7eaf2; border-radius:15px;
  background:linear-gradient(180deg,#fff,#fbfcff);
  box-shadow:0 6px 20px rgba(26,40,80,.035);
}
[data-testid="stMetricLabel"] { color:#78859c; font-size:.7rem; font-weight:750; }
[data-testid="stMetricValue"] { color:#202b4c; font-weight:850; letter-spacing:-.045em; }
[data-testid="stMetricDelta"] { font-size:.68rem; }

/* Inputs, buttons, navigation, data */
.stTextInput input,.stTextArea textarea,[data-baseweb="select"] > div {
  border-radius:10px !important; border-color:#dfe5ef !important; background:#fff !important;
}
.stButton > button,.stDownloadButton > button,[data-testid="stFormSubmitButton"] > button {
  min-height:2.55rem; border-radius:10px; border:1px solid #dfe4ef;
  font-weight:750; transition:transform 150ms ease,box-shadow 150ms ease,border-color 150ms ease;
}
.stButton > button[kind="primary"],[data-testid="stFormSubmitButton"] > button[kind="primary"] {
  color:#fff; border:1px solid #5d56e9;
  background:linear-gradient(112deg,#6861f4,#4c47ca);
  box-shadow:0 7px 17px rgba(86,79,223,.2);
}
.stButton > button:hover,.stDownloadButton > button:hover { transform:translateY(-1px); border-color:#a5a1f7; box-shadow:0 6px 15px rgba(42,52,96,.08); }
[data-testid="stExpander"] { overflow:hidden; border:1px solid #e5eaf2; border-radius:13px; background:#fff; }
[data-testid="stExpander"] summary { color:#283552; font-weight:750; }
[data-testid="stDataFrame"],[data-testid="stTable"] { overflow:hidden; border:1px solid #e5eaf2; border-radius:12px; }
[data-testid="stRadio"] [role="radiogroup"] { gap:.36rem; }
[data-testid="stRadio"] [role="radiogroup"] label {
  padding:.43rem .72rem; border:1px solid #e3e8f1; border-radius:10px;
  background:#fff; font-size:.77rem; font-weight:700;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) {
  border-color:#c9c6ff; background:#f0efff; color:#4841bf;
  box-shadow:inset 0 0 0 1px rgba(98,91,246,.06);
}
[data-testid="stProgressBar"] > div > div { background:linear-gradient(90deg,#716bf3,#3ac6c5); }
[data-testid="stStatusWidget"] { border-radius:14px; }
hr { border-color:#e7ebf3; }

@media (max-width:950px) {
  .block-container { padding:1.2rem 1.15rem 3rem; }
  .ap-hero { grid-template-columns:1fr; padding:1.5rem; }
  .ap-hero-panel { max-width:none; }
}
@media (max-width:640px) {
  .block-container { padding:.8rem .7rem 2.5rem; }
  .ap-hero { gap:1rem; padding:1.2rem; border-radius:18px; }
  .ap-hero h1 { font-size:1.8rem; }
  .ap-hero-copy { font-size:.82rem; }
  [data-testid="stMetric"] { min-height:88px; padding:.7rem; }
}
'''

HERO = '''st.markdown(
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
)'''

BRAND = '''    st.markdown(
        """<div class="ap-brand">
             <div class="ap-brand-mark">A</div>
             <div><div class="ap-brand-name">Agentic Pro</div>
             <div class="ap-brand-sub">Adaptive learning studio</div></div>
           </div>""",
        unsafe_allow_html=True,
    )'''


def replace_exact_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise RuntimeError(f"Could not safely patch {label}: expected 1 anchor, found {n}.")
    return text.replace(old, new, 1)


def main() -> None:
    if not APP.is_file() or not (ROOT / "curriculum_agent").is_dir():
        raise SystemExit("Run this script from the project root (the folder containing app.py and curriculum_agent/).")

    source = APP.read_text(encoding="utf-8")
    original = source

    # Add/update theme loader after Streamlit page configuration.
    page_line = 'st.set_page_config(page_title="Adaptive Curriculum Generator", page_icon="🎓", layout="wide")'
    loader = page_line + '''\n\n# Load the Agentic Pro visual theme from assets/theme.css.\n_THEME_PATH = ROOT / "assets" / "theme.css"\nif _THEME_PATH.is_file():\n    st.markdown(f"<style>{_THEME_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)'''
    if "_THEME_PATH = ROOT / \"assets\" / \"theme.css\"" not in source:
        source = replace_exact_once(source, page_line, loader, "theme loader")

    # Replace an existing v1 or original sidebar identity with the v2 identity.
    if '<div class="ap-sidebrand">' in source:
        pattern = re.compile(r'    st\.markdown\(\s*"""<div class="ap-sidebrand">.*?\n        unsafe_allow_html=True,\n    \)\n', re.S)
        source, count = pattern.subn(BRAND + "\n", source, count=1)
        if count != 1:
            raise RuntimeError("Could not safely replace the earlier sidebar brand block.")
    elif '<div class="ap-brand">' not in source:
        source = replace_exact_once(
            source,
            'with st.sidebar:\n    st.header("⚙️ Configuration")',
            'with st.sidebar:\n' + BRAND + '\n    st.header("⚙️ Configuration")',
            "sidebar brand",
        )

    # Replace either the original plain title or the first-generation hero.
    if '<div class="ap-hero-main">' not in source:
        if '<section class="ap-hero">' in source:
            pattern = re.compile(r'st\.markdown\(\s*"""<section class="ap-hero">.*?\n    unsafe_allow_html=True,\n\)', re.S)
            source, count = pattern.subn(HERO, source, count=1)
            if count != 1:
                raise RuntimeError("Could not safely replace the earlier hero section.")
        else:
            old_title = '''st.title("🎓 AI-Powered Adaptive Curriculum & Assignment Generator")
st.caption("LangGraph multi-agent workflow · hybrid retrieval (BM25 + FAISS) · cross-encoder reranking · adaptive quiz loop")'''
            source = replace_exact_once(source, old_title, HERO, "main hero")

    # Add a stronger content heading above learner setup.
    if "ap-profile-heading" not in source:
        anchor = 'with st.expander("👤 Learner profile", expanded=ss.result is None):'
        heading = '''st.markdown(
    """<div class="ap-section-head ap-profile-heading">
         <div><div class="ap-section-kicker">STEP 01 &nbsp; / &nbsp; GET STARTED</div>
         <div class="ap-section-title">Set up your learning profile</div></div>
         <div class="ap-section-note">Start with a sample or tailor it to your goals</div>
       </div>""",
    unsafe_allow_html=True,
)

'''
        source = replace_exact_once(source, anchor, heading + anchor, "profile section heading")

    # Replace the v1 or original empty state with a cleaner state card.
    if 'class="ap-empty"' in source and 'class="ap-empty-icon"' in source:
        pattern = re.compile(r'    st\.markdown\(\s*"""<div class="ap-empty">.*?\n        unsafe_allow_html=True,\n    \)\n', re.S)
        empty = '''    st.markdown(
        """<div class="ap-empty">
             <div class="ap-empty-icon">✦</div>
             <div><p class="ap-empty-title">Your workspace is ready for its first learning plan</p>
             <p class="ap-empty-copy">Choose a learner profile, add your course material and generate a learning pack.
             Your diagnosis, curriculum, explanations, assignments and evidence will appear here.</p></div>
           </div>""",
        unsafe_allow_html=True,
    )
'''
        source, count = pattern.subn(empty, source, count=1)
        if count != 1:
            raise RuntimeError("Could not safely refresh the existing empty state.")
    else:
        old_empty = '''res = ss.result
if not res:
    st.stop()'''
        empty = '''res = ss.result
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
    st.stop()'''
        source = replace_exact_once(source, old_empty, empty, "empty state")

    # Upgrade the results navigation label without changing the controls or state key.
    source = source.replace(
        "st.markdown('<div class=\"ap-section-kicker\">LEARNING WORKSPACE</div><div class=\"ap-section-title\">Explore your learning pack</div>', unsafe_allow_html=True)",
        "st.markdown('<div class=\"ap-section-head\"><div><div class=\"ap-section-kicker\">YOUR GENERATED CONTENT</div><div class=\"ap-section-title\">Explore your learning pack</div></div><div class=\"ap-section-note\">Diagnosis · learning · assessment · evidence</div></div>', unsafe_allow_html=True)",
    )
    if "YOUR GENERATED CONTENT" not in source:
        anchor = 'VIEWS = ["🩺 Diagnosis", "🗺️ Curriculum", "💡 Explanations", "📝 Assignments", "✅ Quiz & adapt",'
        heading = '''st.markdown('<div class="ap-section-head"><div><div class="ap-section-kicker">YOUR GENERATED CONTENT</div><div class="ap-section-title">Explore your learning pack</div></div><div class="ap-section-note">Diagnosis · learning · assessment · evidence</div></div>', unsafe_allow_html=True)
'''
        source = replace_exact_once(source, anchor, heading + anchor, "results navigation heading")

    # Add sidebar footer once, under retrieval stats.
    if 'class="ap-sidebar-note"' not in source:
        anchor = '''    st.caption(f"**{stats['chunks']} chunks** from {len(stats['sources'])} file(s)  \\\n"
               f"Embeddings: `{stats['embeddings']}`  \\\nReranker: `{stats['reranker']}`")'''
        footer = anchor + '''
    st.markdown(
        """<div class="ap-sidebar-note"><strong>THE AGENTIC PIPELINE</strong>
        <span>Profile analysis → hybrid retrieval → curriculum generation → quiz-driven adaptation</span></div>""",
        unsafe_allow_html=True,
    )'''
        if anchor in source:
            source = source.replace(anchor, footer, 1)
        # Footer is decorative; skip if the stats block differs in another app revision.

    ASSETS.mkdir(parents=True, exist_ok=True)
    backup = APP.with_name("app.py.before_ui_v2.bak")
    if not backup.exists():
        shutil.copy2(APP, backup)

    APP.write_text(source, encoding="utf-8")
    CSS_PATH.write_text(CSS, encoding="utf-8")
    print("Agentic Pro UI v2 applied.")
    print(f"Updated: {APP}")
    print(f"Created/refreshed: {CSS_PATH}")
    print(f"Backup: {backup}")
    print("Run: streamlit run app.py")


if __name__ == "__main__":
    main()
