# PROJECT_CONTEXT.md — handoff guide for developers and AI assistants

> Paste this file (or point the model at it) before asking for changes. It explains what the project is,
> how the code is organised, the design rules, the current status, and how to extend it safely.
> Last updated: 2026-10-29.

## 1. What this project is

**AI-Powered Adaptive Curriculum & Assignment Generator**, a CA-2 project for the *Agentic AI* subject
(team of 3, graded on presentation and viva: Ideation, Technical Implementation, Challenges & Feasibility,
Future Scope, 2 marks each).

**Problem:** students have different prior knowledge and skill gaps; generic plans don't fit them, and
teachers spend a lot of time adapting material.

**Solution:** ingest course material, profile the learner, retrieve relevant material with hybrid retrieval
and reranking, and use a LangGraph multi-agent workflow to generate a personalised curriculum,
explanations, assignments and an MCQ assessment. A quiz attempt updates the learner model and the plan is
regenerated (adaptive loop).

## 2. Tech stack

- Python 3.10–3.12, LangChain core, **LangGraph** (StateGraph, conditional edges, parallel fan-out, MemorySaver)
- Retrieval: `BM25Retriever` (rank_bm25) + **FAISS** with `sentence-transformers/all-MiniLM-L6-v2`
  (langchain-huggingface), weighted **Reciprocal Rank Fusion**, `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker
- LLMs via a factory: Groq (default `llama-3.3-70b-versatile`), OpenAI, Google Gemini, Ollama, or `offline`
- Pydantic v2 schemas for every agent output, Streamlit UI, pytest

## 3. File map

| File | Responsibility |
|---|---|
| `app.py` | Streamlit dashboard. Sidebar: provider/key/model, material source (sample or upload), retrieval sliders. Main: learner profile form, Generate button with live per-node progress, metric row, and 8 views (Diagnosis chart, Curriculum, Explanations, Assignments, Quiz & adapt, Evidence table, Agent trace + workflow graph, Export). Uses a keyed `st.radio` instead of `st.tabs` so the selected view survives reruns. |
| `cli.py` | `python cli.py --profile <json> [--docs DIR] [--out FILE] [-v]`, prints the trace and writes a Markdown pack |
| `curriculum_agent/config.py` | `Settings` dataclass read from env / `.env` (provider, models, chunking, top_k, BM25 weight, thresholds, loop limits, paths) |
| `curriculum_agent/ingestion.py` | Load PDF/DOCX/TXT/MD, clean, `RecursiveCharacterTextSplitter` (800/120), de-duplicate, set `metadata.chunk_id = "<file>#<n>"` |
| `curriculum_agent/retrieval.py` | `KnowledgeBase` (BM25 + FAISS, on-disk FAISS cache in `storage/index/<fingerprint>`), `search()` = BM25 top-n + vector top-n → weighted RRF → reranker → top-k `RetrievedChunk`s. `CrossEncoderReranker` with `LexicalReranker` fallback; HF embeddings with `DeterministicFakeEmbedding` fallback |
| `curriculum_agent/schemas.py` | Pydantic models: `LearnerProfile`, `SkillGap`, `ProfileAnalysis`, `Module`, `Curriculum`, `Explanation(Set)`, `Assignment(Set)`, `RubricItem`, `MCQ`, `Assessment`, `QueryRewrite` |
| `curriculum_agent/prompts.py` | System prompts per agent + shared `GROUNDING_RULES` (cite evidence ids, flag general knowledge) |
| `curriculum_agent/llm.py` | `get_llm()` provider factory (returns `None` for offline / failure). `structured_call(llm, system, user, Schema, fallback)` → tries native structured output, then JSON parse + validate with one repair retry, then the fallback; returns `(result, via)` where via ∈ native/json/fallback |
| `curriculum_agent/state.py` | `CurriculumState` TypedDict (trace uses an `operator.add` reducer), `similarity`/`best_match` (token Jaccard), `number_evidence` (stable S1..Sn citation ids), `ids_for_topic`, `format_evidence` |
| `curriculum_agent/graph.py` | **The workflow.** `build_graph(kb, llm, settings, checkpointer)` defines all nodes as closures and wires them; `run(graph, profile, thread_id, on_step)` streams updates and returns the final state |
| `curriculum_agent/fallbacks.py` | Deterministic, evidence-based generators for every agent (used offline and when an LLM reply fails validation). MCQs are cloze questions built from `**bold**` terms in the notes |
| `curriculum_agent/adaptive.py` | `grade_quiz(questions, answers)` → per-topic scores; `update_profile(profile, topic_scores)` → EMA mastery update (`0.4·old + 0.6·new`), ≥80 → known, <50 → weak, level recomputed |
| `curriculum_agent/grading.py` | `grade_assignment(llm, assignment, submission_text, evidence, level)` → rubric-based evaluation using `structured_call` with deterministic fallback, clamped criterion marks, and citation filtering |
| `curriculum_agent/storage.py` | SQLite persistence (`storage/learnerai.db`): PBKDF2-HMAC-SHA256 signup/login, user profiles, saved plans, quiz attempts, assignment submissions, module completion, and dashboard stats |
| `curriculum_agent/export.py` | `to_markdown(state)` learning pack |
| `data/sample_docs/` | 5 Machine Learning notes (foundations, linear regression + gradient descent, classification + metrics, evaluation/overfitting/regularisation, neural networks). File order `01_..05_` is used as default syllabus order |
| `data/profiles/` | Sample learners: `beginner_riya`, `intermediate_arjun`, `advanced_meera` |
| `tests/` | 11 offline tests (fake embeddings, lexical reranker, a routed fake chat model) |
| `docs/PROJECT_REPORT.md` | Rubric-mapped report (problem, objectives, architecture, FR/NFR, tech, challenges, feasibility, limitations, future scope, team roles, demo script) |
| `docs/VIVA_QA.md` | 15 likely viva questions with answers |
| `outputs/sample_pack_riya_offline.md` | Example generated pack (offline mode) |

## 4. Workflow (graph.py)

```
START → analyze_profile → plan_queries → retrieve → grade_evidence
grade_evidence ──(weak topics & retrieval_attempts < MAX_RETRIEVAL_ATTEMPTS)──> rewrite_queries → retrieve
grade_evidence ──(otherwise)──> plan_curriculum
plan_curriculum → {generate_explanations, generate_assignments, generate_assessment}  (parallel)
all three → review_quality
review_quality ──(plan issues & revision < MAX_REVISIONS)──> plan_curriculum (with feedback)
review_quality ──(otherwise)──> END
Outside the graph: quiz → grade_quiz → update_profile → run again with a new thread_id (plan v2, v3...)
```

Key state fields: `profile, analysis, queries, evidence{topic: [chunk dicts]}, evidence_scores, weak_topics,
retrieval_attempts, curriculum, explanations, assignments, assessment, review, revision_count, feedback, trace`.

Each chunk dict: `chunk_id, source, page, text, bm25_rank, vector_rank, rrf_score, rerank_score`.

Reviewer checks: high-priority gaps covered, hours ≤ 1.2 × budget, no advanced module for a beginner,
explanation and assignment per module, enough valid questions, explanations cited. It **repairs** (drops
malformed MCQs, strips citations that aren't real evidence ids) and **sends back** only plan-level issues.

## 5. Design rules to keep when extending

1. Every LLM call goes through `structured_call` with a Pydantic schema **and** a deterministic fallback. The app must keep working with `LLM_PROVIDER=offline` and with no internet.
2. Every node returns `{"trace": [_trace(node, summary, t0, via=how)]}` so the UI and CLI show it.
3. Loops must stay bounded (settings limits + `recursion_limit` 40 in `run`).
4. Citations use evidence ids from `number_evidence`; never let invented ids through.
5. Use a **new `thread_id` per run** (the trace reducer appends across runs on the same thread).
6. One LLM call per agent for all modules (free-tier rate limits), not one per module.
7. Add or update a test in `tests/` for every new node or behaviour; `python -m pytest` must pass offline.
8. Keep `README.md`, `docs/PROJECT_REPORT.md` and this file in sync when the architecture changes.

## 6. How to add common features

- **New agent node:** write a schema in `schemas.py`, a prompt in `prompts.py`, a fallback in `fallbacks.py`, a closure in `build_graph`, then `g.add_node` and edges. Show its output in a new view in `app.py` (add to `VIEWS`) and in `export.py`.
- **Human-in-the-loop teacher approval:** add a node after `review_quality` that calls `langgraph.types.interrupt(...)`; resume with `Command(resume=...)` from a Streamlit button (MemorySaver is already the checkpointer).
- **Persistent learners / multi-user:** swap `MemorySaver` for `SqliteSaver`/`PostgresSaver` and store `LearnerProfile` per user in a DB.
- **Different vector DB:** replace FAISS in `KnowledgeBase` (only `from_directory`, `from_documents` and `search` touch it).
- **Assignment auto-grading:** new module that takes an `Assignment` + student answer and returns rubric scores with an LLM judge; feed the scores into `update_profile`.
- **Teacher/class dashboard:** aggregate many learners' `analysis.skill_gaps` into a topic × learner heat map in a new Streamlit page (`pages/`).

## 7. Run

```powershell
python -m venv .venv ; .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # add GROQ_API_KEY, or set LLM_PROVIDER=offline
streamlit run app.py        # dashboard
python cli.py --profile data/profiles/beginner_riya.json
python -m pytest
```

## 8. Current status and known gaps

- Done: all features above; 11 tests pass; dashboard verified end-to-end (generate → quiz → adapt to v2) in offline mode.
- **Not yet verified:** a run with a real LLM key and with the real Hugging Face embedding / cross-encoder models (the build environment could not download them). Do one full run before the demo.
- Limitations: MCQ-only mastery, text-only ingestion (no OCR), learner state only in the Streamlit session, single user, no teacher approval step, no auto-grading of assignments.
