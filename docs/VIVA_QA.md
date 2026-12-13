# Likely viva questions and short answers

**1. Why is this "agentic" and not just a RAG chatbot?**
The system decides its own next step. It grades its retrieved evidence and loops back to rewrite queries when evidence is weak, it runs a reviewer that can reject the plan and send it back to the planner, and it adapts the plan from the learner's quiz results. Each agent has a role, a tool (search) or a check, and the control flow is a graph with conditional edges, not a fixed prompt.

**2. Why LangGraph instead of a simple LangChain chain?**
Chains are linear. We need loops (retry retrieval, revise plan), branching (conditional edges), parallel execution (three generators) and shared state with checkpoints. LangGraph's `StateGraph` gives all four.

**3. What is hybrid retrieval and why use it?**
BM25 matches exact words and is great for technical terms; dense vectors match meaning and handle paraphrases. Each misses things the other finds, so we run both and fuse their rankings.

**4. What is Reciprocal Rank Fusion?**
For each document, add `weight / (60 + rank)` from every retriever that returned it. It only uses ranks, so it does not need BM25 scores and cosine scores to be on the same scale. The constant 60 reduces the influence of the very top rank.

**5. Why rerank after fusion?**
The embedding model encodes query and chunk separately (bi-encoder), which is fast but approximate. A cross-encoder reads the query and the chunk together, so it is more accurate; it is too slow for the whole corpus, so we use it only on the ~16 fused candidates.

**6. How do you stop hallucination?**
Answers are built only from retrieved chunks with ids (S1, S2...), the prompts require citations and say to flag general knowledge, and the reviewer removes any citation id that was not actually retrieved.

**7. How do you handle wrong JSON from the LLM?**
Pydantic schemas. We try native structured output, then parse JSON and validate with one repair retry, then use a deterministic fallback. The trace shows which path was used.

**8. How is the curriculum adaptive?**
After the quiz, each question's topic gets a score; the learner's mastery is updated with an exponential moving average (`new = 0.4·old + 0.6·quiz`), topics above 80 move to "known", below 50 to "weak", and the level is recomputed. The workflow then runs again and produces plan v2 focused on what is still weak.

**9. What stops the agent looping forever?**
Hard limits: at most 2 query rewrites, 1 reviewer revision, and LangGraph's recursion limit.

**10. Functional vs non-functional requirements?**
Functional: what the system does (ingest, profile, retrieve, generate, grade, adapt, export). Non-functional: how well it does it (grounded, reliable, fast, cheap, explainable, private, maintainable). See report §2.3–2.4.

**11. What are the limitations?**
MCQ-only mastery estimation, dependence on LLM quality, text-only ingestion, in-memory learner state, and no study with real students yet.

**12. How would you scale it?**
Managed vector DB, Postgres for learner models and LangGraph checkpoints, FastAPI service, caching of common plans, and LMS integration.

**13. Why chunk size 800 with 120 overlap?**
Big enough to keep a definition and its example together, small enough that three chunks per topic fit in the prompt; overlap stops sentences being cut at chunk borders.

**14. What does the evidence threshold do?**
If the best rerank score for a topic is below 0.35, the evidence is treated as insufficient, which triggers the query-rewriting agent.

**15. What happens without internet or an API key?**
`LLM_PROVIDER=offline` uses deterministic generators built from the retrieved text (for example cloze MCQs from bold key terms). If the embedding model cannot download, hashed embeddings and a lexical reranker are used, and BM25 still finds the right chunks.
