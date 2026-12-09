# Retrieval Evaluation Dataset Recipe

## Dataset split

- **Dataset 1 — `data/eval_queries.jsonl` (L3 retrieval):** 21 answerable questions grounded in the five indexed PDFs. Each reference records its document, chunk IDs, section, and page span.
- **Dataset 2 — `data/golden_eval.jsonl` (L1/L2 system behavior):** routing, guardrail, specialist, and end-to-end behavior checks. Keep refusal and out-of-corpus cases here rather than treating them as retrieval facts.

## Chunk-first, beginner-topic workflow

1. Read the actual chunk text and metadata before drafting a question.
2. Select a beginner-relevant concept supported by the chunk, such as budgeting, savings, mutual funds, inflation, compounding, emergency funds, asset classes, or diversification.
3. Write a realistic question in everyday Indian retail-investor language; answer only from the cited passages.
4. Record the exact `document_id`, `source_pdf`, `chunk_ids`, section path, and page span from the chunk records. Mark answerability and evidence sufficiency explicitly.

## Seven query complexity types

- **Factual:** asks for one supported fact or definition.
- **Numerical:** asks for a calculation whose inputs and method appear in the corpus.
- **Procedural:** asks for a supported sequence or set of steps.
- **Contextual:** applies a source-backed concept to a small, realistic scenario.
- **Comparative:** asks how two supported options or concepts differ.
- **Multi-section:** requires evidence from distinct sections or page ranges.
- **Cross-document:** requires evidence from more than one source document.

## Anti-overfitting and evidence boundaries

- Do not copy PDF headings or wording into questions; paraphrase naturally without changing the evidence needed.
- Do not infer missing facts, guarantees, recommendations, or numerical inputs. A question is answerable only when its required claims are supported by its references.
- Keep each answer within the cited passages. Exclude out-of-corpus topics (for example, tax treatment or expense-ratio specifics when absent from these PDFs); reserve such prompts for Dataset 2 and expect a safe “not covered” response.
- Avoid near-duplicate questions and do not tune wording to a particular retriever or chunk ID.

## Chunk-proof scoring

Exact gold chunk IDs count as evidence. To remain valid after re-chunking, a result can also match a gold reference when its document ID agrees, its page range overlaps, and—when both sides provide section paths—the normalized sections match or one is a parent path of the other. Recall counts each reference evidence unit at most once, so several smaller chunks covering the same passage cannot inflate it above 1.0.

## Dataset 2 — `data/golden_eval.jsonl` (L1/L2 system behavior)

Dataset 2 tests end-to-end jobs, routing, safety boundaries, and specialist output—not retrieval ranking. Build each case from the user job:

1. List the user job and the component expected to handle it.
2. Create normal, messy, and trap/boundary variants where they fit the job.
3. Encode observable assertions: expected agent(s), tool calls, citations, numeric fidelity, chart integrity, extraction fields, or guardrail decision.
4. Target **4–5+ independent cases per component** to reduce single-case variance. Count a multi-turn conversation as one case, not one case per turn; treat this as a minimum smoke-test sample, not statistical proof.

The current 36-case set covers 14 routing/conversation cases, 6 Q&A grounding cases, 5 portfolio cases, 4 hybrid synthesizer cases, 3 extraction fixtures, and 4 guardrail cases. Extraction is below the 4–5+ target and should gain another independent fixture before its measured rate is treated as stable.

Include deterministic, non-RAG contracts such as portfolio KPI tools, chart consistency, CSV extraction and summary-row rejection, guardrail precision, and repeated-query cache behavior. Keep out-of-corpus questions (including unsupported tax and exact expense-ratio questions) as refusal traps: the expected behavior is to say the local documents do not establish the answer, not to guess. Do not include them in Dataset 1 retrieval scoring.

## Large-Scale Retrieval Labeling (Planned — Phase 3, Not Active Today)

**Planned — Phase 3 (not active on current 5 PDFs).** When the corpus grows to **20–100+ PDFs**, pool each query’s **top 20** results across Dense, SPLADE, and Hybrid retrieval, then use an LLM/human review workflow to label relevant evidence. Include both **specific** and **vague** user queries.

- **DEV:** maintain reference labels and gate retrieval on Recall@5 and MRR@5.
- **PROD:** use **20% sampled, reference-free judges** for Context Relevance and Faithfulness.
- Promote failing or concerning sampled production queries into DEV, review their evidence labels, and add them to the regression set.
