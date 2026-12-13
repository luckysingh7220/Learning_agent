# AI-Powered Adaptive Curriculum & Assignment Generator
### CA-2 Project Report (Agentic AI) — mapped to the evaluation rubric

| Rubric criterion (2 marks each) | Section |
|---|---|
| 1. Brainstorming and Ideation | §1 |
| 2. Technical Implementation | §2 |
| 3. Challenges and Feasibility | §3 |
| 4. Future Scope | §4 |
| Team roles (3 members) | §5 |

---

## 1. Brainstorming and Ideation

### 1.1 Problem and its significance
Students in the same class start with different prior knowledge, learn at different speeds and prefer different styles (worked examples, coding, reading, diagrams). A single syllabus and one set of assignments is too easy for some students and too hard for others, so gaps stay hidden until the exam. Teachers know this, but adapting notes, assignments and quizzes for every learner by hand takes many hours each week.

Generic AI chatbots do not solve it either. They do not know the course material, so they can teach topics the course does not cover or state facts that disagree with the lecturer's notes, and they do not remember how a student performed last time.

**Significance:** personalised instruction is one of the most effective interventions in education (Bloom's "2 sigma" finding: one-to-one tutoring moved average students well above their peers). An assistant that gives every student a personalised, source-grounded plan, and saves teachers preparation time, has clear value for colleges, coaching institutes and online courses.

### 1.2 Proposed solution
An **agentic AI system** that:
1. **Ingests** the course material (PDF, DOCX, notes) into a searchable knowledge base.
2. **Profiles** the learner from quiz scores, known and weak topics, goal, time available and learning style, and diagnoses ranked **skill gaps**.
3. **Retrieves** the relevant course content for each gap using **hybrid search** (BM25 keyword + vector semantic search) and **reranks** it with a cross-encoder.
4. **Checks the evidence**; if it is weak, an agent **rewrites the query and retries**.
5. **Generates** a week-by-week curriculum, then (in parallel) tailored explanations, assignments with marking rubrics, and an MCQ assessment, all **citing the course material**.
6. **Reviews** the output with guardrails and sends a bad plan back to the planner.
7. **Adapts**: the learner takes the quiz, mastery per topic is updated, and a new plan version is generated.

### 1.3 Objectives
- O1. Personalise learning paths to each learner's measured skill gaps, level, time budget and learning style.
- O2. Ground every explanation, assignment and question in the institution's own material, with citations.
- O3. Improve retrieval relevance with hybrid retrieval and reranking, and recover from poor retrieval automatically.
- O4. Close the loop: re-assess the learner and adapt the plan from real performance.
- O5. Be transparent: show what each agent did, which evidence it used and how good that evidence was.
- O6. Be practical: run on a student laptop with free models, and still work without any API key.

### 1.4 Approach
We model the task as a **graph of specialised agents** (LangGraph) rather than one large prompt. Each agent has one job, a precise prompt and a validated output schema (Pydantic). Control flow is explicit: two loops (retrieval self-correction and reviewer revision) and a parallel fan-out for the three generators. The learner model persists between rounds, which is what makes the system adaptive rather than a one-shot generator.

---

## 2. Technical Implementation

### 2.1 System architecture

```mermaid
graph TD
    subgraph Ingestion [Ingestion pipeline]
      D[PDF / DOCX / TXT / MD] --> L[Loaders + cleaning] --> C[Recursive chunking<br/>800 chars, 120 overlap, dedup]
      C --> B[(BM25 index)]
      C --> F[(FAISS vector index<br/>all-MiniLM-L6-v2)]
    end
    subgraph Agents [LangGraph agent workflow]
      START([start]) --> A[Learner Profiling Agent]
      A --> Q[Query planner]
      Q --> R[Hybrid retriever<br/>BM25 + FAISS, RRF fusion, cross-encoder rerank]
      R --> G{Evidence grader}
      G -- weak --> W[Query Rewriting Agent] --> R
      G -- sufficient --> P[Curriculum Planning Agent]
      P --> E[Explanation Agent]
      P --> S[Assignment Agent]
      P --> T[Assessment Agent]
      E & S & T --> V{Quality Reviewer}
      V -- issues --> P
      V -- approved --> OUT([learning pack])
    end
    B -. keyword search .-> R
    F -. semantic search .-> R
    OUT --> UI[Streamlit UI / CLI / Markdown export]
    UI --> QZ[Learner takes quiz] --> AD[Grade per topic + update mastery] --> START
```

### 2.2 Workflow, step by step

| # | Node (agent) | Input | Output | Agentic behaviour |
|---|---|---|---|---|
| 1 | `analyze_profile` | learner profile, list of course topics (headings) | effective level, ranked skill gaps with mastery, strengths, teaching strategy | Reasons over scores vs self-reported level; prefers topics that exist in the material |
| 2 | `plan_queries` | skill gaps | one search query per gap | |
| 3 | `retrieve` | queries | top-k chunks per topic with BM25 rank, vector rank, RRF score, rerank score | Tool use: hybrid search |
| 4 | `grade_evidence` | rerank scores | evidence score per topic, list of weak topics | **Decision point** (conditional edge) |
| 5 | `rewrite_queries` | weak topics, course vocabulary | improved queries | **Self-correction loop**, max 2 retries |
| 6 | `plan_curriculum` | profile, diagnosis, numbered evidence [S1..Sn], reviewer feedback | modules: week, objectives, difficulty, prerequisites, hours, activities, source ids | Plans under constraints (time budget, level, prerequisite order) |
| 7a | `generate_explanations` | modules + their evidence | level- and style-specific explanations with analogy, worked example, key points, common mistakes, citations | Runs **in parallel** with 7b and 7c |
| 7b | `generate_assignments` | modules + evidence | one assignment per module with deliverables, a 10-mark rubric and hints | parallel |
| 7c | `generate_assessment` | modules + evidence | MCQs with 4 options, answer, explanation, topic, Bloom level | parallel |
| 8 | `review_quality` | everything | checks, score, issues, repairs | **Guardrail + reflection loop** back to the planner (max 1) |
| 9 | Adaptive loop (`adaptive.py`) | quiz answers | per-topic score, updated learner model, plan v2 | Learner model updated with an exponential moving average |

**Retrieval details.** BM25 is strong for exact terms ("F1 score", "Lasso"), vectors are strong for paraphrases ("how wrong is the model" matches "cost function"). We take the top 8 from each, fuse them with weighted Reciprocal Rank Fusion, `score = Σ w / (60 + rank)`, then a cross-encoder reads each (query, chunk) pair together and gives a relevance probability. The top 3 are kept. The best rerank score per topic doubles as the **evidence sufficiency** signal for the grader.

**Grounding and citations.** Retrieved chunks get stable ids (S1, S2, ...). Every generator is told to cite them and to mark anything outside the evidence as general knowledge. The reviewer deletes citations that point to ids that do not exist, so the model cannot invent sources.

**Robust structured output.** `structured_call` first uses the model's native structured output, then falls back to JSON parsing with Pydantic validation and one repair retry, then to a deterministic generator. The trace records which path was used (`native`, `json`, `fallback`).

**Reviewer checks:** high-priority gaps covered; total hours within budget (+20 %); no advanced modules for a beginner; one explanation and one assignment per module; questions well formed; explanations cited. Fixable problems (bad questions, fake citations) are repaired in place; plan-level problems go back to the planner with the issue list as feedback.

### 2.3 Functional requirements
- FR1. Upload and index course material in PDF, DOCX, TXT and Markdown.
- FR2. Capture a learner profile: goal, level, known and weak topics, quiz scores, learning style, hours per week, duration.
- FR3. Diagnose skill gaps with mastery estimates and priorities.
- FR4. Retrieve relevant material with hybrid retrieval and reranking.
- FR5. Generate a week-wise curriculum within the learner's time budget.
- FR6. Generate explanations matched to level and learning style.
- FR7. Generate assignments with deliverables, marking rubric and hints.
- FR8. Generate an MCQ assessment with answers, explanations and Bloom levels.
- FR9. Grade a quiz attempt, update the learner model and regenerate an adapted plan.
- FR10. Show citations, retrieved evidence with scores, and an agent execution trace.
- FR11. Export the learning pack as Markdown and JSON.

### 2.4 Non-functional requirements
- **Accuracy / groundedness:** outputs cite course chunks; invented citations are removed.
- **Reliability:** schema validation on every agent output, retries, bounded loops (no infinite cycles), deterministic fallbacks.
- **Performance:** one LLM call per agent (not per module); the three generators run in parallel; FAISS index cached on disk; a full run is expected to take well under a minute on Groq (not benchmarked yet).
- **Cost:** free-tier LLMs (Groq / Gemini) and local open-source embeddings and reranker; offline mode costs nothing.
- **Usability:** single-page Streamlit app with live progress; CLI for batch use.
- **Explainability:** per-node trace, retrieval score table, reviewer checks.
- **Portability / maintainability:** pure Python, provider-agnostic LLM factory, configuration via `.env`, modular package, automated tests.
- **Privacy:** documents and embeddings stay on the local machine; only the prompt text goes to the chosen LLM API (or nothing, with Ollama / offline).

### 2.5 Technologies, tools and techniques

| Layer | Technology | Why |
|---|---|---|
| Agent orchestration | **LangGraph** `StateGraph`, conditional edges, parallel fan-out/fan-in, `MemorySaver` checkpointer | Explicit, inspectable control flow with loops and state |
| LLM framework | **LangChain** core: chat models, messages, `with_structured_output`, retrievers, documents | Standard abstractions; swap providers without code changes |
| LLMs | Groq `llama-3.3-70b-versatile` (default), OpenAI `gpt-4o-mini`, Google `gemini-2.0-flash`, Ollama (local) | Free / low cost, fast |
| Keyword retrieval | `BM25Retriever` (rank_bm25) | Exact term matching |
| Vector retrieval | **FAISS** + `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface` | Fast local semantic search |
| Fusion | Weighted Reciprocal Rank Fusion (implemented in `retrieval.py`) | Combines rankings without score calibration |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Higher precision than bi-encoders |
| Ingestion | `pypdf`, `python-docx`, `RecursiveCharacterTextSplitter` | Structure-aware chunking |
| Validation | **Pydantic v2** schemas | Typed, validated agent outputs |
| UI | **Streamlit** | Fast interactive demo |
| Testing | **pytest** with fake embeddings and a fake chat model | Runs offline in CI |

Techniques: Retrieval-Augmented Generation, hybrid search, reranking, query rewriting (corrective RAG), multi-agent decomposition, plan-and-execute, reflection / critic loop, structured output, learner modelling (knowledge tracing with an exponential moving average), Bloom's taxonomy for question design.

---

## 3. Challenges and Feasibility

### 3.1 Technical and practical challenges, with our mitigations

| Challenge | Why it matters | Mitigation in this project |
|---|---|---|
| Hallucination (content not in the notes) | Students learn wrong facts | RAG with citations; generators told to flag general knowledge; reviewer strips invalid citations |
| Poor retrieval for vague topics ("metrics") | Wrong or thin context | Hybrid BM25 + vectors, cross-encoder rerank, evidence grading with query rewrite and retry |
| Malformed LLM output (broken JSON, missing fields) | Pipeline crashes | Pydantic validation, native structured output, repair retry, deterministic fallback |
| Infinite agent loops | Cost and hang | Hard limits: 2 retrieval retries, 1 revision, LangGraph recursion limit 40 |
| Free-tier rate limits (Groq tokens per minute) | Failed calls | One call per agent for all modules, evidence truncated, client auto-retry with back-off |
| Quality of generated questions | Ambiguous or wrong answer keys | Schema checks (valid index, unique options), reviewer drops malformed items, answer explanations cite evidence |
| Scanned PDFs / tables / formulas | Text lost at ingestion | Text PDFs supported now; OCR and table parsing listed as future work |
| Cold-start learner (no quiz scores) | Weak diagnosis | Uses self-reported level and weak topics, and tops up with course topics; first quiz then calibrates |
| Model download blocked on campus networks | App fails to start | Automatic fallback to hashed embeddings + lexical reranker (BM25 still gives good recall) |
| Teacher trust and academic integrity | Adoption | Every output shows sources and trace; exports are editable; teacher review step proposed in §4 |

### 3.2 Feasibility
- **Technical:** every component is mature open-source software; the prototype is fully implemented and tested (11 automated tests) and runs on a normal laptop (CPU only, about 1 GB RAM for the models).
- **Economic:** zero licence cost. With Groq or Gemini free tiers a full plan costs nothing; with a paid model such as `gpt-4o-mini` a plan uses roughly 15–25k tokens, well under one rupee.
- **Operational:** a teacher only uploads notes; a student only fills a short profile. No training of models is required.
- **Time:** built within the CA-2 timeline by a 3-member team (see §5).

### 3.3 Limitations
- Mastery estimation uses MCQ results only; it cannot judge open-ended answers or code yet.
- Quality depends on the LLM; small local models give weaker plans.
- Text-only ingestion: images, diagrams, equations in scanned PDFs are not understood.
- The learner model is in session memory; no database or multi-user login in the prototype.
- No formal validation with real students yet; improvement in learning outcomes is a hypothesis to test.

---

## 4. Future Scope

### 4.1 Improvements and enhancements
- **Auto-grading of assignments** with an LLM judge using the generated rubric, plus code execution in a sandbox for coding tasks.
- **Better learner modelling**: Bayesian Knowledge Tracing or Deep Knowledge Tracing per concept, spaced-repetition scheduling of reviews.
- **Prerequisite knowledge graph** extracted from the material, so ordering uses real concept dependencies.
- **Human-in-the-loop**: LangGraph `interrupt` so a teacher approves or edits the plan before students see it.
- **Richer ingestion**: OCR for scanned notes, table and LaTeX equation parsing, lecture video transcripts.
- **Evaluation harness**: RAGAS-style faithfulness and answer-relevance metrics, retrieval recall@k on a labelled question set.

### 4.2 Scalability and real-world application
- Replace FAISS with a managed vector database (Qdrant, pgvector, Pinecone) and store learner models in PostgreSQL; expose the graph as a FastAPI / LangGraph Server API with a persistent checkpointer (SQLite / Postgres) for thousands of concurrent learners.
- Cache retrieval and generations per (topic, level, style) so common plans are reused across students.
- Integrate with LMS platforms (Moodle, Google Classroom, Canvas) through LTI to read grades and push assignments.
- Applications: college courses, coaching for competitive exams, corporate upskilling and onboarding, MOOCs, school remedial teaching.

### 4.3 Additional features
- Multilingual explanations (Hindi and regional languages) and text-to-speech for accessibility.
- Voice tutor / chat mode grounded in the same knowledge base.
- Teacher dashboard: class-wide skill-gap heat map, at-risk learner alerts.
- Gamification: streaks, badges, progress tracking across plan versions.
- Plagiarism-resistant assignment variants (same objective, different data per student).
- Mobile app with offline download of the learning pack.

---

## 5. Suggested team roles (3 members)

| Member | Responsibility | Files to present |
|---|---|---|
| Member 1 — Retrieval engineer | Ingestion, chunking, BM25 + FAISS, RRF, reranker, evidence grading | `ingestion.py`, `retrieval.py` |
| Member 2 — Agent engineer | LangGraph workflow, prompts, schemas, structured output, reviewer and loops | `graph.py`, `prompts.py`, `schemas.py`, `llm.py` |
| Member 3 — Product and evaluation | Streamlit UI, adaptive quiz loop, tests, report and demo | `app.py`, `adaptive.py`, `tests/`, `docs/` |

## 6. Demo script (5 minutes)
1. Show the problem with the beginner profile (Riya: low scores in gradient descent and metrics).
2. Click Generate; narrate the live agent steps.
3. Open Evidence: point out BM25 rank vs vector rank vs rerank score.
4. Open Curriculum and Explanations: personalisation and citations.
5. Take the quiz badly on one topic and well on another, click Adapt, and show plan v2 changing.
6. Open Agent trace: reviewer checks and the workflow graph. Mention the offline fallback and tests.
