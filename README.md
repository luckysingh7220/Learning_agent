# LearnerAI — Adaptive Curriculum & Assignment Studio

An agentic AI application that reads academic material and a learner's profile, diagnoses the learner's skill gaps, and generates a **personalised curriculum, explanations, assignments and an assessment**. A quiz attempt updates the learner model and the plan **adapts** in the next round.

Built with **LangChain + LangGraph**, hybrid retrieval (**BM25 + FAISS vectors**, fused with Reciprocal Rank Fusion), **cross-encoder reranking**, and a self-correcting multi-agent workflow.

> CA-2 (Agentic AI) project. The full write-up mapped to the four rubric criteria is in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md), and likely viva questions are in [`docs/VIVA_QA.md`](docs/VIVA_QA.md).

---

## Deployment

For the Streamlit Community Cloud deployment steps, secrets configuration, and smoke-test checklist, see [`DEPLOYMENT.md`](DEPLOYMENT.md). The app entry point is `app.py`.

## 1. Features

| Capability | How it is done |
|---|---|
| Document ingestion | PDF, DOCX, TXT and MD files are loaded, cleaned, split into overlapping chunks (800 / 120 chars) and de-duplicated, with chunk ids for citations |
| Hybrid retrieval | `BM25Retriever` (keyword) + `FAISS` with `all-MiniLM-L6-v2` embeddings (semantic), fused with weighted Reciprocal Rank Fusion |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each (query, chunk) pair; the scores also measure evidence quality |
| Learner profiling | An agent turns quiz scores, known / weak topics, goal and learning style into ranked skill gaps and an effective level |
| Self-correcting retrieval | If evidence for a topic is weak, a query-rewriting agent rewrites the query and retrieval is retried (max 2 times) |
| Generation | Curriculum planner, then three agents **in parallel**: explanations, assignments (with marking rubric), MCQ assessment (with Bloom levels) |
| Guardrails | A reviewer checks gap coverage, time budget, difficulty, citations and question validity, repairs small issues and sends bad plans back to the planner |
| Adaptive loop | Quiz answers are graded per topic, mastery is updated (moving average), and the plan is regenerated as v2, v3 and so on |
| Auth & history | SQLite user accounts (PBKDF2-HMAC-SHA256) + Guest demo mode, persistent learner profiles, saved plans, quiz history, and module completion tracking |
| Assignment grading | Submit written or uploaded solutions (`.txt`, `.md`, `.py`) for rubric-based LLM auto-grading (with deterministic offline fallback) and apply scores to adapt the plan |
| Transparency | Live progress per node, an agent trace, retrieval scores (BM25 rank, vector rank, RRF, rerank) and a citation index |
| Offline mode | With no API key, every agent uses a deterministic evidence-based fallback, so the app always runs |
| Export | Markdown learning pack and raw JSON |

## 2. Architecture

```mermaid
graph TD
    START([start]) --> A[analyze_profile<br/>Learner Profiling Agent]
    A --> Q[plan_queries]
    Q --> R[retrieve<br/>BM25 + FAISS -> RRF -> cross-encoder]
    R --> G{grade_evidence}
    G -- weak evidence and retries left --> W[rewrite_queries<br/>Query Rewriting Agent]
    W --> R
    G -- evidence ok --> P[plan_curriculum<br/>Curriculum Planning Agent]
    P --> E[generate_explanations]
    P --> S[generate_assignments]
    P --> T[generate_assessment]
    E --> V{review_quality<br/>guardrails + auto-repair}
    S --> V
    T --> V
    V -- plan issues and revision left --> P
    V -- approved --> END([end])
    END -. learner takes quiz .-> U[grade_quiz + update_profile]
    U -. regenerate plan v2 .-> START
```

Every node reads and writes one shared, typed `CurriculumState`. The run is checkpointed with LangGraph's `MemorySaver`, so each plan version is a separate thread whose history can be inspected.

## 3. Project structure

```
Learner_agent/
├── app.py                     # Streamlit UI (LearnerAI)
├── cli.py                     # command-line runner
├── curriculum_agent/
│   ├── config.py              # settings from .env
│   ├── ingestion.py           # loaders + chunking
│   ├── retrieval.py           # hybrid retrieval, RRF, rerankers, FAISS cache
│   ├── schemas.py             # Pydantic models for every agent output
│   ├── prompts.py             # agent prompts
│   ├── llm.py                 # LLM factory + validated structured output
│   ├── state.py               # LangGraph state + citation helpers
│   ├── graph.py               # the LangGraph workflow (nodes, edges, loops)
│   ├── fallbacks.py           # deterministic offline generators
│   ├── adaptive.py            # quiz grading + learner model update
│   ├── grading.py             # assignment rubric auto-grading
│   ├── storage.py             # SQLite auth, saved plans, quiz & assignment history
│   └── export.py              # Markdown export
├── data/
│   ├── sample_docs/           # 5 sample Machine Learning notes
│   └── profiles/              # 3 sample learners (beginner, intermediate, advanced)
├── tests/                     # pytest suite (runs fully offline)
├── outputs/                   # generated packs (an offline sample is included)
└── docs/
    ├── PROJECT_REPORT.md      # rubric-mapped report
    └── VIVA_QA.md
```

## 4. Setup and run (Windows)

Requires **Python 3.10 to 3.12**.

```powershell
cd "C:\Users\Lucky\Desktop\All File\Learner_agent"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and paste a free **Groq** key (https://console.groq.com/keys) into `GROQ_API_KEY`. You can use OpenAI or Gemini instead by changing `LLM_PROVIDER`, or set `LLM_PROVIDER=offline` to run with no key at all.

On macOS / Linux use `source .venv/bin/activate` and `cp .env.example .env`.

### Web app

```powershell
streamlit run app.py
```

1. Pick the LLM provider in the sidebar (you can also paste the key there).
2. Use the sample ML notes or upload your own PDFs / notes.
3. Load a sample learner or edit the profile, then click **Generate personalised learning pack**.
4. Watch each agent finish live, then browse Diagnosis, Curriculum, Explanations, Assignments, Evidence and Agent trace.
5. Open **Quiz & adapt**, answer, submit, then click **Adapt** to get plan v2 built from your results.
6. Download the pack from **Export**.

The first run downloads the embedding model (~90 MB) and the cross-encoder (~90 MB) from Hugging Face; later runs use the cache and the saved FAISS index in `storage/`.

### Command line

```powershell
python cli.py --profile data/profiles/beginner_riya.json
python cli.py --profile data/profiles/intermediate_arjun.json --docs "D:\my_course_pdfs" --out outputs\arjun.md -v
```

### Tests

```powershell
python -m pytest
```

The tests use hashed embeddings and the lexical reranker, so they need no internet or API key. They cover hybrid retrieval, the query-rewrite loop, the reviewer sending a bad plan back to the planner (with an invented citation being stripped), the adaptive learner-model update, and a full end-to-end run.

## 5. Configuration

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `openai`, `google`, `ollama` or `offline` |
| `LLM_MODEL` | provider default | e.g. `llama-3.3-70b-versatile`, `gpt-4o-mini`, `gemini-2.0-flash` |
| `EMBEDDING_PROVIDER` | `huggingface` | `fake` for offline tests |
| `RERANKER` | `cross-encoder` | `lexical` for a no-download fallback |
| `TOP_K` | 3 | chunks kept per topic after reranking |
| `BM25_WEIGHT` | 0.5 | weight of BM25 vs vectors in RRF |
| `EVIDENCE_THRESHOLD` | 0.35 | minimum rerank score for evidence to count as sufficient |
| `MAX_RETRIEVAL_ATTEMPTS` | 2 | query-rewrite retries |
| `MAX_REVISIONS` | 1 | reviewer to planner loops |

## 6. Troubleshooting

- **`429 rate limit` on Groq**: the client retries automatically; if it persists, set `LLM_MODEL=llama-3.1-8b-instant` or wait a minute.
- **Hugging Face download blocked** (college network): set `EMBEDDING_PROVIDER=fake` and `RERANKER=lexical`. BM25 then carries retrieval and the app still works.
- **`faiss` install fails**: make sure you are on Python 3.10 to 3.12 (64-bit).
- The trace column `via` shows how each agent answered: `native` (structured output), `json` (parsed and validated) or `fallback` (deterministic generator).
