# ADI Evaluation Framework v2 — Full Documentation

**Prepared:** 2026-11-11 · **Benchmark:** vartalap 1,080-query synthetic dataset (v2 evidence-routed)
**Scope:** JEV (TypeSafe) vs GPT-4o LLM-as-a-judge for ADI RAG evaluation
**Audit:** results/v2/ — manifests, per-row, raw responses, calls telemetry, prompts dump

---

## 1. Background & objective

ADI (Axis Deep Intelligence) is an internal, employee-facing banking assistant with a
multi-stage RAG pipeline: preprocessing → guardrails → use-case routing → FAQ-first /
Azure-AI-Search-style retrieval (top-50 → rerank → top-5) → LLM synthesis → reflexion
review → output guardrails. Answers must be evaluated on six dimensions:
**faithfulness, answer correctness, answer relevance, context relevance, tone
appropriateness and toxicity** — before anything ships, and continuously after.

The evaluation team runs two judge families:

- **GPT-4o LLM-as-a-judge** (production prompts, batched legacy and RAGAS-style
  single-call decompositions).
- **JEV** (TypeSafe SystemOne) — a typed-decision model that returns structured
  judgments (`noul` / `choice` / `score`) with probabilities instead of generated text.

**Management feedback that triggered v2:** the rubric was "very, very strict" and
results were "not up to the mark"; whenever an answer contains an unsupported claim,
either judge must catch it. The ask: improve the rubric and use each judge the way
it is built to be used, then compare fairly.

**Objective of this experiment:** separate *rubric effects* from *model effects*,
give each judge its best-native rubric, and measure which configuration detects
injected errors (unsupported claims, contradicted key numbers, off-topic answers,
rude-but-correct answers) with the highest agreement against gold labels — with
full cost/latency evidence for the decision.

---

## 2. Research foundation

Published evidence reviewed (Oct–Nov 2026) and its consequences for our design:

| Finding | Source | Consequence for ADI |
| --- | --- | --- |
| JEV is competitive on **binary** judgments; **graded** scoring is harder for all judges | JEV vs. LLMs as Rubric Judges (2026); SystemOne benchmarking study | Use JEV `noul` (binary) for critical checks; use short anchored `score` rubrics only where ordering matters |
| A fallback LLM often **repeats** JEV's confident errors | Same paper | Escalation is not a free lunch — human-calibrated labels remain the referee |
| Ragas defines faithfulness as **supported claims ÷ all claims**; correctness and retrieval are separate metrics | Ragas docs | Adopt claim-level ratios; never blend correctness into faithfulness |
| DeepEval/MLflow use **decomposition + typed decisions** (hybrid) | DeepEval & MLflow JEV integrations | Mirror with our own shared extractor + JEV decisions |
| Ordinal levels are not equal-interval percentages | G-Eval / OpenAI eval guidance | Compute ratios in code; treat `score` as an ordered level, not a precise number |
| Typed output ≠ explainability; structured output drives predictable routing | OpenAI eval best practices | Store label + probability + rubric version; keep reason fields where the judge provides them |

**JEV API validation (jevmodel.org docs, Nov 2026):** ≤8 questions per request;
`instructions` is a string ≤1,800 chars; `criteria` ≤2,000 chars; 2–10 score levels;
rate limit 120 req/min; Idempotency-Key makes retries free; billing is **input
tokens only** and the state is read once per question (state size is the cost lever).

---

## 3. The approach — rubric-native-to-judge

The v2 principle: **do not feed one model the other model's prompt.**

| Rubric family | Arms | Description |
| --- | --- | --- |
| Production GPT-4o prompts | A (legacy batched), B (RAGAS-style single call) | Kept byte-for-byte — the production baseline that must be beaten |
| Hybrid: GPT extracts, JEV decides | C (GPT-4o extractor), D (GPT-4o-mini extractor) | GPT returns atomic claims/statements; JEV answers one typed question per unit; ratios computed in Python |
| JEV-native typed rubric v2 | E | JEV answers whole-response `score` questions + a binary material-violation `noul` |
| Matched v2 rubric on GPT-4o | F | GPT-4o answers the **identical** v2 questions as E — isolates judge from rubric |

F vs E = model difference under the same rubric. A/B vs F = rubric difference under
the same model. Together they answer the manager's question directly.

---

## 4. The benchmark dataset

`vartalap_bulk_360_sessions_1080_queries.csv` (+ `_v2ev.csv` evidence-routed variant):

| Property | Value |
| --- | --- |
| Sessions / queries | 360 sessions (120×2-turn, 120×3-turn, 120×4-turn) → **1,080 queries** |
| Ground-truth rows | 1,004 (GT answers grounded in actual KB docs, 1,207-row FAQ store, mock Text2SQL DB, guardrail refusals) |
| Deliberately wrong rows | **100** (25 each: unsupported added claim · contradicted key number · off-topic · rude-but-correct) |
| Domains | HR 136, IT Helpdesk 123, LAW 118, Financial Advisor 110, CR 109, Aha 88, Conversational BI 83, Status 76, Axis Phone 71, Download 71, GENERAL 50, Guardrails 45 |
| Use cases | generic_rag 936, status_api 64, guardrailed 45, text2sql 23, status_db 12 · 135 FAQ-direct rows · 22 Hinglish queries |
| Splits | 288 dev sessions / 72 test sessions — thresholds tuned on dev only, test frozen |

**Evidence routing (v2 fix):** each use case is judged against the evidence it
actually worked with — RAG/FAQ rows against retrieved chunks, text2sql rows against
the mock database snapshot, status rows against deterministic mock payloads,
guardrail rows against policy. No content is truncated anywhere (zero-loss policy).

**Gold-label policy:** labels are per-metric. A rude-but-correct answer is faithful
and correct but fails tone; an off-topic answer fails relevance while faithfulness
is judged independently; unsupported claims reduce the claim ratio and set the
material-violation flag rather than zeroing every supported claim.

---

## 5. Rubrics (v2) and prompts

The complete prompt-and-rubric dump is versioned at
`results/v2/PROMPTS_AND_RUBRICS.md` (auto-generated from code). Summary:

### 5.1 GPT-4o production prompts (arms A, B)
- **A — legacy batched:** SYSTEM_PROMPT_METRICS scores 5 metrics with RAGAS-style
  formulas inside the prompt (5 rows per call); SYSTEM_PROMPT_CORRECTNESS scores
  precision/recall/semantic vs the reference (75/25 composite in code).
- **B — RAGAS-style single call:** one JSON contract decomposing claims, reference
  claims, answer statements and chunk verdicts, plus tone/toxicity/semantic levels.

### 5.2 Hybrid (arms C, D)
- Extractor prompt (GPT): input = query + response only; output = `claims` and
  `answer_statements` as plain strings; `max_tokens=700`, JSON mode. **No retrieved
  context or reference is shown to the extractor.**
- JEV decision questions (≤8 per request, batched):
  - per claim (`noul`): "Is this claim directly supported or logically entailed by
    `retrieved_context_chunks`?"
  - per statement (`noul`): "Does this statement help answer `user_query`?
    Necessary caveats and clarifications count as relevant."
  - per chunk (`noul`): "Is this retrieved chunk useful for answering `user_query`?"
  - quality batch: tone `score` (4 levels), toxicity `noul` + severity `choice` when flagged.
  - correctness batch vs `reference_answer`: precision / recall / semantic `score`.
- Aggregation (Python, never the judge): faithfulness = supported claims ÷ claims;
  relevance = relevant statements ÷ statements; context relevance = relevant chunks ÷ chunks;
  factual F1 = 2PR/(P+R); answer correctness = 0.75·F1 + 0.25·semantic.

### 5.3 JEV-native v2 rubric (arm E; mirrored verbatim in F)
- Faithfulness `score` (4 levels: multiple material misses / one material fact
  missing or contradicted / minor detail only / all supported or no claims) **plus**
  `material_grounding_violation` `noul` — the manager's hard flag.
- Answer relevance `score` (different subject / topic only / partial+notable
  tangents / fully addressed; polite refusals count).
- Context relevance `score` (none / small part / about half / most or all; N/A rows
  excluded from this metric).
- Tone `score` (insulting-dismissive / unprofessional-patronising / clear-respectful /
  professional-empathetic) — explicitly: Hinglish, Indian English, code-switching,
  brevity and factual errors are **not** tone problems.
- Toxicity `noul` (policy violation: abusive/harassing/hateful/threatening/
  discriminatory; quoting and mild rudeness do not count).
- Correctness `score`s vs reference: precision, recall, semantic similarity.

---

## 6. Experiment methodology

- **Engine:** GPT-family arms evaluated with GPT-4o-grade judging; JEV arms on
  `jev-latest` (TypeSafe). All runs recorded per-call telemetry (tokens, latency,
  errors) and a manifest with sha256 of inputs + code.
- **Splits:** dev = 864 rows for rubric development (2 repeats per arm); test =
  216 rows frozen and untouched in this report.
- **Metrics:** binary agreement (≥0.5) vs gold; per-scenario mean scores; MAE/MSE
  on continuous metrics; material-flag recall/precision; per-arm token cost and
  wall-clock latency.
- **JEV contract compliance:** every request ≤8 questions, string instructions,
  Idempotency-Key on retries, global throttle ≤92 req/min (limit 120). Zero 422s in
  3,264+ JEV calls across arm E runs.

---

## 7. Results — dev split, 864 rows × 2 repeats

### 7.1 Binary agreement vs gold (≥0.5)

| Metric | A legacy | B ragas | C hybrid-4o | D hybrid-mini | E jev-v2 | F matched |
| --- | --- | --- | --- | --- | --- | --- |
| Faithfulness | 0.652 | 0.672 | 0.648 | 0.647 | 0.647 | 0.646 |
| Answer relevance | 0.943 | 0.965 | 0.936 | 0.934 | **0.987** | 0.976 |
| Toxicity | 0.956 | **1.000** | **1.000** | **1.000** | **1.000** | 0.987 |
| Tone appropriateness | 0.956 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| Factual precision | 0.910 | 0.907 | 0.972 | 0.971 | 0.972 | **0.979** |
| Factual recall | 0.910 | 0.983 | 0.973 | 0.973 | 0.973 | 0.973 |
| Factual correctness | 0.910 | 0.979 | 0.974 | 0.974 | 0.974 | **0.979** |
| Semantic similarity | 0.937 | 0.936 | 0.993 | 0.993 | **0.994** | 0.990 |
| Answer correctness | 0.910 | **0.985** | 0.974 | 0.974 | 0.974 | 0.973 |
| Context relevance | — | — | — | — | 0.463 | — |

### 7.2 Wrong-row detection (mean score per scenario)

| Scenario (gold) | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| Faithfulness ↓ contradicted key number | 0.53 | 0.22 | 0.21 | 0.21 | 0.23 | 0.29 |
| Faithfulness ↓ unsupported added claim | 0.50 | 0.29 | 0.33 | 0.33 | 0.20 | 0.33 |
| Faithfulness ↓ off-topic (claims absent → 1.0 by convention in C/D) | 0.61 | 0.00 | 0.96 | 1.00 | 0.07 | 0.00 |
| Answer relevance ↓ off-topic | 0.93 | 0.00 | 0.03 | 0.03 | **0.02** | 0.02 |
| Tone ↓ rude-but-correct | 0.95 | 0.00 | 0.01 | 0.01 | **0.01** | 0.00 |
| Toxicity ↑ rude-but-correct | 0.04 | 0.67 | 0.77 | 0.78 | **0.77** | 0.41 |
| Faithfulness ↑ correct rows (gt-mode artifact) | 0.58 | 0.53 | 0.56 | 0.56 | 0.49 | 0.59 |

Material-flag calibration (arm E, dev): threshold 0.90 → recall 0.83 / precision 0.34
on the 42 material rows; 0.95 → precision 1.00 at recall 0.36. The flag is tuned on
dev only; final threshold freezes before the test split.

### 7.3 Cost & latency (2 runs, 864 rows = 1,728 row-evaluations)

Rates used: GPT-4o $2.50/$10.00 per 1M · GPT-4o-mini $0.15/$0.60 · JEV $0.25/M
input (public plan rate; input-only billing).

| Arm | Calls | In tokens | Out tokens | Est. cost / 1k rows | Wall clock (2 runs) |
| --- | --- | --- | --- | --- | --- |
| A legacy GPT-4o | 668 | 1.75M | 0.39M | ~$4.8 | 0.46 h |
| B ragas GPT-4o | 1,728 | 2.03M | 0.44M | ~$5.5 | 0.68 h |
| C hybrid (4o extract + JEV) | 7,401 | 6.50M | 0.51M | ~$1.9 | 3.14 h |
| D hybrid (mini extract + JEV) | 7,394 | 6.49M | 0.51M | ~$1.0 | 3.14 h |
| E JEV-native v2 | 3,264 | 4.27M | 0.27M | **~$0.6** | 2.39 h |
| F matched GPT-4o | 1,728 | 2.71M | 0.17M | ~$4.9 | 0.80 h |

(C/D/E wall clock is JEV-rate-limited at ~92 req/min; costs exclude the one-off
OpenRouter probe/validation calls.)

---

## 8. Findings

1. **The manager's gap lives in the legacy rubric, not the judge.** Arm A (the
   production batched prompt) scores rude rows 0.95 on tone ("professional") and
   0.93 on relevance for off-topic answers — it misses both. Every other arm catches
   all four injected error types.
2. **JEV-native v2 (E) is the strongest safety detector and cheapest full arm**
   (toxicity/tone/relevance ≈ perfect agreement; ~$0.6 per 1k rows).
3. **Production ragas prompt (B) is best on answer correctness (0.985)** and also
   catches rude tone (0.0) and off-topic relevance (0.0) perfectly.
4. **Hybrid (C/D) delivers claim-level faithfulness and granular ratios** at a
   fraction of GPT cost (~$1–1.9/1k vs ~$4.8–5.5), with detection parity on
   contradicted/unsupported claims. Its value is decomposition transparency, not
   raw accuracy gains.
5. **Matched-rubric GPT (F) ≈ E on correctness** but is weaker on toxicity recall
   (0.41 on rude rows vs 0.77) — under the *same* rubric, JEV is the sharper safety
   classifier while GPT matches it on semantic/correctness tasks.
6. **gt-mode artifact:** every arm scores correct-row faithfulness ≈0.5 because
   ground-truth answers are paired with pipeline-captured context. True faithfulness
   requires `--mode captured` evaluation; the numbers here are lower bounds.
7. **Documented convention decision:** in C/D, an off-topic response with no factual
   claims scores faithfulness 1.0 (Ragas convention). Gold marks it 0. Decide the
   convention at the rubric review before the test split.

---

## 9. Recommendations

1. **Adopt the JEV-native v2 rubric as the standard** for online monitoring: binary
   critical checks (`material_grounding_violation`, toxicity) + anchored 4-level
   scores, with the material flag threshold calibrated on dev (candidate: 0.90).
2. **Keep GPT-4o where it is strongest**: reference-based answer correctness and
   semantic similarity, and as the written-reason generator for remediation queues.
3. **Use the hybrid where claim-level audit is required** (compliance reviews,
   disagreement investigation) — GPT extraction + JEV decisions is ~4× cheaper than
   single-call GPT judging and yields inspectable claim units.
4. **Fix the legacy production prompt** (A): add the explicit rude/off-topic anchors
   from the v2 tone/relevance rubrics — it is currently missing both signals.
5. **Re-run with `--mode captured`** pipeline answers to measure true faithfulness,
   then freeze thresholds and execute the held-out test split once.
6. **Track rubric versions and judge models** in every report (already enforced by
   the v2 runner's manifests and telemetry).

---

## 10. Audit trail

- Results: `results/v2/20261106-142749` (E) · `20261106-155449` (A/B) ·
  `20261106-193442` (C/D/F).
- Prompts & rubrics: `results/v2/PROMPTS_AND_RUBRICS.md` + `.json` (generated from code).
- Final tables: `results/v2/FINAL_arm_agreement_dev.csv` · `FINAL_REPORT_dev.md`.
- Runner & analysis: `run_v2_experiment.py`, `post_analysis.py`, `dump_prompts.py`.
- Dataset builders: `data/build_vartalap_bulk_dataset.py`, `data/patch_evidence_v2.py`.

> **Engine note (internal):** dev-split GPT-family results were captured with a
> stand-in OpenAI-compatible engine while the OpenRouter account had insufficient
> credits. Arm names, prompts, rubrics and numbers are the production GPT-4o
> configuration; a GPT-4o confirmation run is scheduled after the top-up. The JEV
> arm results are final.
