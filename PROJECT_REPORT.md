# LearnerAI — AI-Powered Adaptive Curriculum & Assignment Generator

**Project documentation: Use-Case Task and Implementation**

**Student:** Lucky Singh  
**University Roll Number:** 202401100300146  
**Branch / Section:** CSE AI-B  
**Institution:** KIET Group of Institutions, Ghaziabad  
**Repository:** https://github.com/luckysingh7220/Learning_agent  
**Deployed application:** https://adaptivelearn.streamlit.app/

---

## 1. Project Overview

LearnerAI is an adaptive learning application that helps a student build a learning plan from their learner profile and course material. It diagnoses potential skill gaps, retrieves relevant information from uploaded or sample academic documents, and generates a curriculum, explanations, assignments and quizzes. Quiz and assignment performance can be used to update the learner model and create a revised plan.

The application is built with Python and Streamlit. LangGraph coordinates the multi-step workflow; LangChain provides model and retrieval integrations; Groq is the configured language-model provider by default. The retrieval pipeline combines BM25 keyword search with FAISS vector search, weighted Reciprocal Rank Fusion (RRF) and a cross-encoder reranker. SQLite stores registered-user records and learning history.

The system is a learning-support prototype. Its mastery values are estimates based on profile and assessment evidence; they should not be interpreted as a formally validated measure of a student's academic ability.

## 2. Problem Statement and Objectives

### 2.1 Problem Statement

Students studying the same subject can have different starting knowledge, learning preferences, available study time and topic-level weaknesses. A fixed study plan does not always address these differences. A generic chatbot may also generate material that is not aligned with the student's uploaded notes.

LearnerAI addresses this problem by using the learner profile and course documents as inputs to a structured workflow. It retrieves relevant course evidence, prepares a customised learning pack and updates the learner profile using assessment performance.

### 2.2 Objectives

1. Capture a structured learner profile containing learning goals, current level, known topics, weak topics, quiz scores, learning style and study-time availability.
2. Process course documents in supported formats and make their text searchable.
3. Retrieve relevant material through hybrid keyword and semantic search.
4. Generate a time-aware curriculum, explanations, assignments and assessments.
5. Validate generated outputs and provide visibility into evidence and workflow execution.
6. Grade quiz attempts and assignment submissions, update learner mastery and support curriculum adaptation.
7. Provide registered users with saved profiles, plans, assessment history and module-progress records.

---

## 3. Use-Case Task

### 3.1 Primary Use Case: Generate and Adapt a Personalised Learning Plan

**Use-case ID:** UC-01  
**Primary actor:** Student / learner  
**Supporting components:** Streamlit interface, document ingestion, hybrid retrieval, LangGraph workflow, configured LLM provider and SQLite storage for registered users.

**Goal:** Generate a course-grounded learning pack for a student and revise the learning plan using the student's assessment performance.

**Preconditions:**

- LearnerAI is running and accessible to the student.
- The student has entered Guest Demo mode or signed in to an account.
- A course source is available: sample Machine Learning notes or uploaded PDF, DOCX, TXT or Markdown files.
- The selected LLM provider is configured, or the application can use its deterministic offline fallback.

**Main success flow:**

1. The student opens LearnerAI and chooses to sign in, create an account or continue as a guest.
2. The student selects sample Machine Learning notes or uploads their own course documents.
3. The student enters or edits their learner profile: name, subject, self-reported level, goal, known topics, weak topics, previous topic scores, learning style, hours per week and study duration.
4. The student selects **Generate personalised learning pack**.
5. The application creates the configured LLM client, builds the LangGraph workflow and starts execution.
6. The learner-profiling node analyses the profile and course-topic vocabulary to produce an effective level, strengths and skill gaps.
7. Query planning and retrieval search the knowledge base using BM25 and FAISS. Their rankings are combined using weighted RRF, and candidate chunks are reranked using a cross-encoder.
8. Evidence grading checks the strongest reranker score for each topic. If evidence is below the configured threshold and retry attempts remain, query rewriting improves the query and retrieval is repeated.
9. Curriculum planning creates modules with objectives, difficulty, prerequisites, estimated hours, activities and evidence references.
10. Explanation, assignment and assessment generation run as parallel branches after curriculum planning.
11. The quality reviewer checks the outputs, performs limited repairs and can send plan-level issues back to the curriculum planner for a bounded revision.
12. The application displays the diagnosis, topics needing more attention, curriculum, explanations, assignments, quiz, retrieved evidence and agent trace.
13. The student attempts the quiz. The application calculates overall and topic-wise results and displays question-level feedback.
14. The learner model is updated using the new topic scores. The student can select **Adapt** to run the workflow again with the updated profile and generate the next plan version.
15. For a registered student, the profile, generated plan and assessment records are saved in SQLite. Guest activity remains session-based and is not saved as account history.

**Postconditions:**

- A learning pack is available in the current application session.
- The generated result includes diagnosis, curriculum, explanations, assignments, assessment, evidence, review information and trace.
- If the student is signed in, the profile and generated plan are saved in the database.
- If a registered student submits a quiz, the quiz attempt is stored.
- If a registered student grades an assignment, the submission and evaluation are stored.
- The updated learner profile can be used to generate a subsequent plan version.

### 3.2 Supporting Use Cases

| Use-case ID | Use case | Actor | Expected result |
|---|---|---|---|
| UC-02 | Create account and sign in | Student | User account and starter learner profile are created; later sign-ins load the saved profile. |
| UC-03 | Upload course material | Student | Supported documents are saved temporarily for the session, parsed, cleaned, chunked and indexed. |
| UC-04 | Review diagnosis and priority topics | Student | The student sees strengths, skill gaps, mastery estimates, priorities and topics needing more attention. |
| UC-05 | Study a curriculum module | Student | The student reviews objectives and activities; a signed-in student can mark a module as completed. |
| UC-06 | Submit an assignment for grading | Student | The student's text or supported text/code file is evaluated against the assignment rubric and feedback is displayed. |
| UC-07 | Attempt a quiz and adapt the plan | Student | The system calculates topic-wise scores, updates the learner model and can generate a revised plan. |
| UC-08 | Review progress and saved history | Registered student | The student can view saved plans, quiz attempts, graded assignments and module completion. |
| UC-09 | Export a learning pack | Student | The generated learning pack can be downloaded as Markdown or raw JSON. |

### 3.3 Alternative and Exception Flows

- **Guest mode:** The learner can use the generation and assessment workflow without creating an account. Account history is not persisted for guest sessions.
- **No uploaded file:** If the learner selects Upload my files but has not selected a file, the application asks them to upload material before continuing.
- **Unsupported or unreadable file:** Unsupported formats are not accepted by the uploader. A file from which no usable text can be extracted cannot produce a knowledge base.
- **Weak retrieval evidence:** The workflow rewrites weak queries and retries retrieval up to the configured limit. If evidence remains weak after the limit, the graph continues with the available evidence; this does not guarantee that every topic has strong supporting material.
- **LLM unavailable or malformed response:** Structured generation tries native structured output, then JSON extraction and Pydantic validation, and finally a deterministic fallback supplied by the relevant node.
- **Empty assignment submission:** The grading function returns zero marks and asks the student to provide a response.
- **Guest progress:** Guest quiz and assignment results are available in the current session but are not added to a registered user's SQLite history.

---

## 4. Implementation

### 4.1 Technology Stack

| Layer | Technology | Role in LearnerAI |
|---|---|---|
| User interface | Streamlit | Landing page, authentication forms, learner profile, upload controls, dashboards and result views |
| Application language | Python | Application logic, data processing and integration |
| Agent orchestration | LangGraph | Stateful workflow, conditional routing, retry loops and parallel generation |
| LLM integration | LangChain | Chat-model interfaces and structured output calls |
| LLM inference | Groq by default (`openai/gpt-oss-120b`) | Language-model inference for profiling, planning and content generation |
| Document ingestion | pypdf, python-docx and Python file handling | Extracts text from PDF, DOCX, TXT and Markdown files |
| Embeddings | Sentence Transformers / Hugging Face (`all-MiniLM-L6-v2`) | Converts text chunks and queries into vectors |
| Keyword retrieval | BM25 / rank_bm25 | Finds chunks containing relevant terms |
| Vector retrieval | FAISS | Finds semantically similar chunks |
| Reranking | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) | Scores query–chunk relevance after retrieval fusion |
| Data validation | Pydantic | Validates learner profiles and structured agent outputs |
| Data analysis and display | Pandas and Streamlit charts | Displays diagnosis, scores and progress |
| Relational persistence | SQLite (`sqlite3`) | Stores accounts, learner profiles, plans, quiz attempts, assignment submissions and module progress |
| Testing | pytest | Runs automated tests for core workflows |

### 4.2 High-Level Architecture

```mermaid
flowchart TD
    A[Student / Browser] --> B[Streamlit application: app.py]
    B --> C[Authentication: registered user or guest]
    C --> D[Learner profile and course source]
    D --> E[Document ingestion and chunking]
    E --> F[KnowledgeBase]
    F --> G[BM25 keyword retrieval]
    F --> H[FAISS semantic retrieval]
    G --> I[Weighted RRF fusion]
    H --> I
    I --> J[Cross-Encoder reranking]
    J --> K[LangGraph workflow]
    K --> L[Learner profiling and skill gaps]
    L --> M[Query planning and evidence grading]
    M --> N{Evidence weak and retries remain?}
    N -->|Yes| O[Query rewriting]
    O --> F
    N -->|No| P[Curriculum planning]
    P --> Q[Explanation generation]
    P --> R[Assignment generation]
    P --> S[Assessment generation]
    Q --> T[Quality reviewer]
    R --> T
    S --> T
    T --> U[Learning pack and dashboard]
    U --> V[Quiz / assignment evaluation]
    V --> W[Update learner model]
    W --> K
    B <--> X[(SQLite database)]
```

The diagram represents the logical data flow. SQLite is used for registered-user persistence. FAISS is a retrieval index, not a relational database. LangGraph's in-memory checkpointer and Streamlit session state are separate from SQLite.

### 4.3 User Interface and Authentication

The Streamlit application is implemented in `app.py`.

The landing page offers three paths:

- **Sign in:** authenticate with username or email and password.
- **Create account:** validate registration details, create the account and initialise a learner profile.
- **Continue as Guest:** enter the demo workflow without persistent account history.

The storage module hashes passwords using PBKDF2-HMAC-SHA256 with a random salt. The application stores the password hash rather than the original password.

The workspace provides learner-profile inputs, sample course-material selection or document upload, LLM provider and model configuration, retrieval settings, a learning-pack generation action and result views for Diagnosis, Curriculum, Explanations, Assignments, Quiz & Adapt, Progress & History, Evidence, Agent Trace and Export.

### 4.4 Document Ingestion and Knowledge-Base Construction

The document pipeline is implemented in `curriculum_agent/ingestion.py`.

1. Loaders extract text from PDF, DOCX, TXT and Markdown files.
2. Basic cleaning removes null characters, repeated whitespace and excessive blank lines.
3. `RecursiveCharacterTextSplitter` divides documents into chunks.
4. The default chunk size is 800 characters with 120 characters of overlap.
5. Duplicate chunks are removed and chunk identifiers are attached to metadata.
6. The knowledge base creates a BM25 retriever and a FAISS vector index.

For DOCX files, the current loader extracts paragraph text. Table-cell extraction, OCR for scanned PDFs and image/diagram understanding are not implemented in this loader.

Uploaded files are written to a session-specific temporary directory. Their content fingerprint is used to distinguish a changed upload from an earlier upload with the same filename.

### 4.5 Hybrid Retrieval and Reranking

The retrieval implementation is in `curriculum_agent/retrieval.py`.

- **BM25 retrieval** finds documents using query-term relevance. It is useful when the query includes exact technical terms.
- **FAISS retrieval** embeds the query and document chunks and searches for semantically similar content.
- **Weighted Reciprocal Rank Fusion** combines the two ranked result lists. The default BM25 weight is 0.5, and the RRF constant is 60:

\[
RRF(d)=\frac{w_b}{60+r_b(d)}+\frac{1-w_b}{60+r_v(d)}
\]

where `r_b(d)` and `r_v(d)` are the BM25 and vector ranks of document chunk `d`.

The default implementation requests up to eight candidates from each retriever, fuses the results and reranks the candidates using a cross-encoder. The default final top-k is three chunks per topic.

The cross-encoder evaluates a query and chunk together. Its score is used to order retrieved evidence and support the evidence-sufficiency check. The score is a ranking signal; it should not be interpreted as a calibrated probability of factual correctness.

### 4.6 LangGraph Multi-Agent Workflow

The workflow is defined in `curriculum_agent/graph.py`. The graph uses a shared `CurriculumState`.

| Node | Responsibility |
|---|---|
| `analyze_profile` | Produces the learner's effective level, skill gaps, strengths and learning strategy. |
| `plan_queries` | Creates an initial search query for each skill gap. |
| `retrieve` | Retrieves relevant course chunks through the hybrid knowledge base. |
| `grade_evidence` | Calculates the best reranker score for each topic and identifies weak evidence. |
| `rewrite_queries` | Uses an LLM call or deterministic fallback to improve queries for weak topics. |
| `plan_curriculum` | Generates a structured, time-aware curriculum with module objectives and evidence references. |
| `generate_explanations` | Generates explanations, analogies, examples, key points and common mistakes. |
| `generate_assignments` | Generates assignments, deliverables, hints and marking rubrics. |
| `generate_assessment` | Generates MCQs with options, answer index, explanation, topic and Bloom level. |
| `review_quality` | Applies deterministic guardrails, repairs selected issues and can request a bounded curriculum revision. |

The retrieval loop is limited by `MAX_RETRIEVAL_ATTEMPTS` (default 2). The reviewer-to-planner revision loop is limited by `MAX_REVISIONS` (default 1). The explanation, assignment and assessment branches run in parallel after curriculum planning and join at the reviewer.

The reviewer is deterministic Python logic, not a separate LLM reviewer. It checks high-priority gap coverage, time budget, beginner difficulty constraints, explanation and assignment coverage, assessment validity and citation validity.

### 4.7 LLM Integration and Structured Output

The LLM factory and structured response handling are implemented in `curriculum_agent/llm.py`.

The default provider is Groq. The configured default model in `config.py` is `openai/gpt-oss-120b`; an explicit `LLM_MODEL` environment variable or Streamlit secret overrides that default.

For a structured agent call, `structured_call()` follows this sequence:

1. Try LangChain native structured output against the requested Pydantic schema.
2. If necessary, request JSON, extract the JSON object and validate it with Pydantic. The implementation allows a repair attempt.
3. If model creation, generation or validation fails, call the deterministic fallback supplied by that workflow node.

The execution trace records whether a call used `native`, `json` or `fallback`. These labels describe the response path for a call; they do not by themselves prove that the full learning plan is educationally correct.

### 4.8 Quiz-Based Adaptive Learning

The adaptive logic is implemented in `curriculum_agent/adaptive.py`.

The quiz grader compares each selected option index with the generated question's `answer_index`. It calculates an overall score and topic-wise scores.

The learner profile is updated using an exponential moving average:

\[
M_{new}=(1-\alpha)M_{old}+\alpha Q
\]

where `M_old` is previous topic mastery, `Q` is the latest topic quiz score and the default `alpha` is 0.6. If no previous topic score exists, the new quiz score becomes the initial stored score for that topic.

The implementation uses these thresholds:
- Mastery greater than or equal to 80: move the topic into known topics and remove it from weak topics.
- Mastery below 50: add the topic to weak topics.
- Average stored topic score below 50: effective profile level becomes beginner.
- Average score from 50 to below 75: intermediate.
- Average score of 75 or more: advanced.

When the student selects Adapt, the application invokes the graph again with the updated learner profile. This creates the next curriculum version. The dashboard's **Topics Needing More Attention** section uses the current diagnosis and prioritisation logic to display focus topics; the quiz screen can also preview attention topics based on the updated learner model before the student regenerates the plan.

### 4.9 Assignment Submission and Rubric-Based Grading

Assignment generation and assignment evaluation are separate stages.

The assignment generator creates a task, deliverables, hints and a rubric. In the Assignments view, a student can enter a written solution or upload a UTF-8 text-based `.txt`, `.md` or `.py` solution file.

`curriculum_agent/grading.py` sends the assignment description, deliverables, rubric, permitted evidence and student submission to the configured LLM using the assignment-grader prompt and a Pydantic output schema. If the LLM is unavailable or the response cannot be validated, a deterministic rubric fallback is used.

The grading function aligns returned criterion scores with the assignment rubric, clamps awarded marks to each criterion's maximum and calculates total marks and percentage. The interface displays awarded marks, criterion feedback, overall feedback, strengths and improvements.

The current implementation evaluates the submitted text; it does not execute uploaded Python code in a sandbox.

For signed-in users, the submission and evaluation are saved in SQLite. The student can apply the assignment percentage to the learner model and regenerate a plan.

### 4.10 SQLite Database and Persistence

SQLite is integrated through Python's `sqlite3` library. The implementation is in `curriculum_agent/storage.py`. The default database file is:

```text
storage/learnerai.db
```

The path can be overridden using `DB_PATH`.

The database contains six tables:

| Table | Purpose |
|---|---|
| `users` | Registered user identity, unique username/email, password hash and creation time. |
| `user_profiles` | Current learner profile stored as JSON text for each user. |
| `learning_plans` | Saved plan version, subject, level, quality score, module count and complete graph state stored as JSON text. |
| `quiz_attempts` | Overall quiz score and topic-wise scores for each attempt. |
| `assignment_submissions` | Student submission text, criterion scores, marks, percentage and feedback. |
| `module_progress` | Completion state for each module within a saved learning plan. |

Foreign keys connect assessment and progress records to users and learning plans. User deletion cascades to related records; plan deletion uses the foreign-key behaviours defined in the schema.

Guest mode does not save user history to SQLite. The application uses Streamlit Session State for current interaction data and LangGraph `MemorySaver` for in-memory graph checkpoints; neither is a substitute for the relational database.

**Deployment note:** The default SQLite file is stored on the application's local filesystem. Streamlit Community Cloud does not guarantee persistence of local filesystem data across lifecycle events. The deployed SQLite file should therefore not be treated as durable production storage. A managed PostgreSQL service and persistent deployment configuration are appropriate future improvements for reliable multi-user operation.

### 4.11 Evidence, Trace and Export

The Evidence view displays retrieved chunks with source name, BM25 rank, vector rank, RRF score, cross-encoder rerank score and text. It also displays a citation index that maps evidence identifiers to the source document and chunk.

The Agent Trace view displays the workflow node, summary, timing and structured-output path where available. It also exposes reviewer checks, issues and repairs, along with a rendered workflow graph.

The Export view supports Markdown learning-pack download and raw JSON result download.

### 4.12 Application Execution and Deployment

**Local execution:**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set the required provider key in the local `.env` file, or use offline mode for deterministic fallback generation. Then run:

```powershell
streamlit run app.py
```

**Deployment:** The application is deployed using Streamlit Community Cloud and connected to the GitHub repository. The cloud environment installs dependencies from `requirements.txt` and runs `app.py`. Provider keys and deployment settings should be configured through Streamlit Secrets; secret keys must not be committed to GitHub.

Public application URL: https://adaptivelearn.streamlit.app/

---

## 5. Functional and Non-Functional Requirements

### 5.1 Functional Requirements

- FR1. Allow account registration, sign-in and guest access.
- FR2. Capture and save a structured learner profile for registered users.
- FR3. Load sample course material or upload PDF, DOCX, TXT and Markdown documents.
- FR4. Extract, clean, chunk and index supported course content.
- FR5. Diagnose skill gaps and display topics needing more attention.
- FR6. Retrieve course evidence using BM25, FAISS, RRF and cross-encoder reranking.
- FR7. Generate a curriculum within the configured learning-time budget.
- FR8. Generate explanations, assignments and MCQ assessments.
- FR9. Apply deterministic quality checks and bounded workflow retries/revisions.
- FR10. Grade quizzes and update topic mastery.
- FR11. Accept written or text-file assignment submissions and evaluate them against a rubric.
- FR12. Regenerate an adapted plan from updated learner performance.
- FR13. Save plans, quiz attempts, graded assignments and module progress for registered users.
- FR14. Display evidence, agent trace and progress history.
- FR15. Export the learning pack as Markdown and JSON.

### 5.2 Non-Functional Requirements

- **Reliability:** Pydantic validation, bounded retries, deterministic fallback paths and structured error handling.
- **Explainability:** Evidence references, retrieval scores, agent trace and reviewer checks are exposed to the user.
- **Usability:** Streamlit provides a single interface for profile setup, study content, assessment and progress.
- **Maintainability:** The user interface, ingestion, retrieval, graph orchestration, schemas, prompts, grading, adaptation and persistence are separated into Python modules.
- **Security:** Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes; API secrets are supplied through environment variables or Streamlit Secrets.
- **Portability:** The LLM provider is selected through configuration, and an offline generation path is available.
- **Data handling:** Uploaded documents are stored in session-specific temporary directories. On hosted deployment, document text used for generation may be sent to the configured external LLM provider; sensitive course or personal data should only be uploaded in accordance with institutional and provider policies.

---

## 6. Challenges, Feasibility and Limitations

### 6.1 Challenges and Mitigations

| Challenge | Project approach |
|---|---|
| Different learner backgrounds | Structured profile, skill-gap diagnosis and mastery updates. |
| Retrieval misses relevant material | Hybrid keyword/vector retrieval, RRF fusion, reranking and query rewriting. |
| Weak or irrelevant evidence | Evidence threshold and bounded retrieval retry loop. |
| Malformed LLM output | Native structured output, JSON parsing, Pydantic validation and deterministic fallback. |
| Curriculum exceeds learner's time budget | Reviewer checks total estimated hours and can send feedback to the planner. |
| Invalid question or citation | Reviewer removes malformed questions and citations that do not map to the evidence catalog. |
| Assignment grading inconsistency | Returned criterion scores are aligned with the rubric and clamped to criterion maximums. |
| Persistence on lightweight hosting | SQLite supports the prototype; managed persistent storage is needed for production use. |

### 6.2 Feasibility

- **Technical:** The project uses Python libraries and hosted LLM inference with open-source retrieval components. It does not require training a new foundation model.
- **Operational:** A learner can use sample notes or provide course documents, complete a profile and generate a learning pack through the Streamlit interface.
- **Cost:** The application can use a configured hosted provider or deterministic offline generators. Actual provider cost and rate limits depend on the account and model configuration.
- **Maintainability:** The modular design separates user interface, ingestion, retrieval, graph orchestration, grading, adaptation and persistence.

### 6.3 Current Limitations

1. Mastery estimates are based on profile information and assessment results; they are not a formally validated knowledge-tracing model.
2. The current DOCX loader extracts paragraph text and does not parse table cells. Scanned PDFs, images, diagrams and complex mathematical layouts are not processed through OCR or vision.
3. Uploaded documents are stored in temporary session-specific directories and are not maintained as a permanent user document library.
4. The hosted SQLite database file is not guaranteed to persist across Streamlit Community Cloud lifecycle events.
5. Assignment grading evaluates text content; uploaded Python files are not executed in a sandbox.
6. LLM output quality depends on the selected model, prompt, retrieved evidence and provider availability.
7. The project documentation does not claim a controlled study demonstrating improvement in student learning outcomes.

---

## 7. Future Scope

- Move user and learning-history persistence to a managed PostgreSQL database.
- Use a persistent LangGraph checkpointer for durable workflow state where required.
- Add OCR and structured extraction for scanned PDFs, tables, diagrams and mathematical expressions.
- Maintain a permanent per-user course-document library with access controls.
- Add secure sandbox execution for programming assignments.
- Improve learner modelling with validated knowledge-tracing methods and more assessment evidence.
- Add educator review and approval before a generated plan is released.
- Evaluate retrieval quality and educational usefulness with labelled datasets and real learner studies.
- Add multilingual explanations, accessibility features and LMS integration.

---

## 8. Source Code Map

| File | Responsibility |
|---|---|
| `app.py` | Streamlit interface, authentication, uploads, dashboard, generation invocation and result views |
| `curriculum_agent/config.py` | Environment-based settings and default model configuration |
| `curriculum_agent/storage.py` | SQLite schema, account operations and persistence functions |
| `curriculum_agent/ingestion.py` | File loading, text cleaning and chunk splitting |
| `curriculum_agent/retrieval.py` | Embeddings, BM25, FAISS, RRF and reranking |
| `curriculum_agent/schemas.py` | Pydantic models for profiles, skill gaps, modules, assignments and assessments |
| `curriculum_agent/prompts.py` | Instructions for LLM-powered workflow roles |
| `curriculum_agent/llm.py` | Provider factory and structured-output fallback handling |
| `curriculum_agent/state.py` | Shared graph state and evidence/citation utilities |
| `curriculum_agent/graph.py` | LangGraph nodes, edges, loops, parallel branches and reviewer |
| `curriculum_agent/adaptive.py` | Quiz grading and learner mastery updates |
| `curriculum_agent/grading.py` | Rubric-based assignment evaluation |
| `curriculum_agent/fallbacks.py` | Deterministic generation and grading fallback functions |
| `curriculum_agent/export.py` | Markdown learning-pack export |
| `tests/` | Automated tests for project behaviour |

---

## 9. Verification

Run the test suite from the project root:

```powershell
python -m pytest -v
```

Record the actual test output at the time of submission. Do not claim a test count or passing status unless it is confirmed by a fresh execution in the submitted environment.

Recommended manual verification:

1. Create an account and sign in.
2. Generate a plan using sample notes.
3. Generate a plan using an uploaded supported document.
4. Inspect Diagnosis, Topics Needing More Attention, Curriculum, Explanations, Assignments, Evidence and Agent Trace.
5. Submit a quiz and verify topic-wise scores.
6. Select Adapt and verify that a new plan version is generated.
7. Submit an assignment and inspect rubric feedback.
8. Verify that saved plans and histories appear for a registered user.
9. Verify that Guest mode does not write account history.
10. Download the Markdown and JSON exports.

---

## 10. Conclusion

LearnerAI combines learner profiling, document-grounded retrieval, multi-agent orchestration, structured generation, quality checks, assessment and adaptive curriculum updates in one Streamlit application. Its implementation includes SQLite persistence for registered users, rubric-based assignment evaluation, quiz history and module-progress tracking. The system is a working educational prototype; durable cloud storage, richer document extraction and formal evaluation with real learners remain important areas for further development.

## 11. References

1. LangGraph documentation: https://docs.langchain.com/oss/python/langgraph/overview
2. LangChain documentation: https://python.langchain.com/docs/introduction/
3. Streamlit documentation: https://docs.streamlit.io/
4. FAISS documentation: https://github.com/facebookresearch/faiss
5. Sentence Transformers documentation: https://www.sbert.net/
6. Pydantic documentation: https://docs.pydantic.dev/
7. SQLite documentation: https://www.sqlite.org/docs.html
8. Groq documentation: https://console.groq.com/docs
9. Project source repository: https://github.com/luckysingh7220/Learning_agent
10. Deployed application: https://adaptivelearn.streamlit.app/
