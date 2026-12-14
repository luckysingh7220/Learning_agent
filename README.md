# LearnerAI — Adaptive Curriculum & Assignment Studio

LearnerAI is an adaptive learning application that uses a learner profile and course material to diagnose skill gaps, retrieve relevant evidence, generate a personalised curriculum, explanations, assignments and assessments, and adapt the next plan using assessment results.

**Student:** Lucky Singh · **Roll No.:** 202401100300146 · **Branch:** CSE AI-B · **Institution:** KIET Group of Institutions

**Live application:** https://adaptivelearn.streamlit.app/  
**Detailed project documentation:** [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md)

## Use-Case Task

The primary use case is to help a student generate and follow a personalised learning plan based on their current knowledge and academic material.

1. A student signs in, creates an account or enters Guest Demo mode.
2. The student selects sample Machine Learning notes or uploads PDF, DOCX, TXT or Markdown course documents.
3. The student enters a learning profile containing subject, current level, goal, known topics, weak topics, learning style, previous scores and available study time.
4. The student generates a learning pack.
5. LearnerAI diagnoses skill gaps, retrieves course evidence through hybrid RAG, generates a curriculum and creates explanations, assignments and MCQ assessments.
6. The student studies the modules, submits assignments and attempts the quiz.
7. The application evaluates performance, updates topic mastery and can generate a revised curriculum.
8. Registered users can revisit saved plans, quiz attempts, graded assignments and module progress. Guest activity is session-only.

The detailed use-case specification, preconditions, main flow, postconditions and alternative flows are documented in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md#3-use-case-task).

## Implementation

The application is implemented with Python and Streamlit. LangGraph coordinates the workflow; LangChain provides model and retrieval integrations; Groq is the default LLM provider. The retrieval pipeline combines BM25 keyword search, FAISS semantic search, weighted Reciprocal Rank Fusion and cross-encoder reranking.

The implementation is divided into these main stages:

1. **Ingestion:** load PDF, DOCX, TXT and Markdown files; clean text; split into overlapping chunks and attach source metadata.
2. **Knowledge base:** construct BM25 and FAISS retrieval components from the chunks.
3. **Learner diagnosis:** analyse the learner profile and identify skill gaps, mastery estimates, priorities and strengths.
4. **Evidence retrieval:** retrieve chunks for each topic, combine rankings with RRF, rerank them and retry weak queries within a configured limit.
5. **Content generation:** plan the curriculum, then generate explanations, assignments and assessments through parallel graph branches.
6. **Quality review:** apply deterministic checks, repair selected issues and request a bounded planner revision when plan-level issues remain.
7. **Assessment and adaptation:** grade quizzes topic-wise, update mastery using an exponential moving average and regenerate the learning plan. Written assignment submissions can also be evaluated against their rubric.
8. **Persistence:** use SQLite for registered accounts, learner profiles, saved plans, quiz attempts, assignment submissions and module progress. Guest mode does not save account history.

### Main Technologies

| Component | Technology |
|---|---|
| UI | Streamlit |
| Language | Python |
| Agent orchestration | LangGraph |
| LLM integration | LangChain |
| Default inference provider/model | Groq / `openai/gpt-oss-120b` |
| Keyword retrieval | BM25 |
| Vector retrieval | FAISS |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Structured validation | Pydantic |
| Relational database | SQLite |
| Testing | pytest |

See the full implementation details, architecture diagram, data model, workflow, limitations and verification checklist in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md).

## Repository Structure

```text
Learner_agent/
├── app.py
├── cli.py
├── curriculum_agent/
│   ├── adaptive.py
│   ├── config.py
│   ├── export.py
│   ├── fallbacks.py
│   ├── grading.py
│   ├── graph.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── prompts.py
│   ├── retrieval.py
│   ├── schemas.py
│   ├── state.py
│   └── storage.py
├── data/
│   ├── profiles/
│   └── sample_docs/
├── docs/
│   ├── PROJECT_REPORT.md
│   └── VIVA_QA.md
├── tests/
├── requirements.txt
└── README.md
```

## Local Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set the required provider key in `.env`, or select offline mode for deterministic fallback generation.

Run the application:

```powershell
streamlit run app.py
```

Run tests:

```powershell
python -m pytest -v
```

Record the actual test output before reporting a pass count.

## Important Implementation Notes

- The SQLite database defaults to `storage/learnerai.db`; `DB_PATH` can override the location.
- Uploaded course documents are stored in session-specific temporary directories.
- `MemorySaver` is an in-memory LangGraph checkpointer; it is not the relational database.
- Streamlit Community Cloud does not guarantee persistence of files stored on its local filesystem. A managed persistent database is recommended for production use.
- Uploaded Python assignment files are evaluated as text; the application does not execute them in a sandbox.
- API keys belong in `.env` or Streamlit Secrets and must not be committed to GitHub.

## Deployment

The project is deployed on Streamlit Community Cloud:

https://adaptivelearn.streamlit.app/

For setup, secrets configuration and deployment verification, see [`DEPLOYMENT.md`](DEPLOYMENT.md).
