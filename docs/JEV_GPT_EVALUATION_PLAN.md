# ADI Evaluation Framework v2 — JEV vs GPT Experiment Plan

> **Status:** PLAN — approved for review before implementation.
> **Scope:** [jev_judge_eval/](../jev_judge_eval/) only. Dataset: `vartalap_bulk_360_sessions_1080_queries.csv` + gold.
> **Sources validated 2026-11-06:** jevmodel.org/docs, jevmodel.org/pricing, github.com/jev-ai/system-one-jev, plus measured runs in `results/`.

---

## 1. Ground rules (agreed with the user)

1. **Each judge runs its best-native rubric.** We do NOT feed the production GPT
   prompt to JEV and we do NOT rewrite the production GPT prompt. Two rubric
   families:
   - **GPT family:** production prompts unchanged (`adi_gt_evaluator.py` legacy
     5-rows/call prompt; `judge_arms.py` RAGAS-style single-call prompt).
   - **JEV family:** a new JEV-native typed rubric (`noul` / `choice` / `score`
     per metric), designed for JEV's strengths and its documented API limits.
2. The production GPT prompt (`RAGAS_SYSTEM` in `judge_arms.py`) is the baseline
   that must be *beat or matched*, not replaced silently.
3. `--mode gt` results and `--mode captured` results stay separate.
4. Dev split tunes; test split is frozen and run once at the end.

---

## 2. JEV documentation validation — findings that change our code

| # | Doc fact | Impact on us |
| --- | --- | --- |
| V1 | **Max 8 questions per request** (validator returns 422 otherwise) | `judge_arms._hybrid_row()` builds 16+ questions in ONE payload → must split into batched requests of ≤8 |
| V2 | **`instructions` must be a string (≤1,800 chars)**, telling the model what to decide | Our `correctness_questions()` and hybrid noul questions pass **dicts** — works today but is off-contract and bloats tokens; convert to strings |
| V3 | `criteria` ≤2,000 chars/question; `choice` 2–20 options; `score` 2–10 levels | Our 4-level scores are fine |
| V4 | `state` ≤1,000,000 chars (serialized) | Not a binding limit for us |
| V5 | **Billing = input tokens ONLY. Output free. Failed/timeout requests free.** | README's "$0.046 per 1k rows" predates current pricing and was computed differently — recompute from `usage.input_tokens` at the team's actual rate |
| V6 | **State is read by every question → billed once per question.** Estimate: `Σ ceil((state+question)/4)` | Cost lever #1: trim state (drop empty history, avoid duplicating context in both `retrieved_context` and chunks, cap chunk text) |
| V7 | Rate limit **120 req/min per key**; `429 rate_limit_error` | Add a token-bucket/worker cap in the harness; keep `--workers` under the limit |
| V8 | `Idempotency-Key` (≤100 chars) makes retries free | Our `_post` retries without it — add per-row keys so retry storms can't double-bill |
| V9 | Score responses: `{"score": 1.4, "confidence": ...}` — **no level probabilities** in the current (Jev 1.14) schema; `noul` returns `{"noul": p}`; `choice` returns `{"choice", "probabilities", "confidence"}` | Our `score_row()` already reads `answer["score"]` directly → **compatible**. But `matched-gpt` and raw dumps assumed probabilities; verify before reuse |
| V10 | Current model = Jev 1.14 (`jev-latest`); code pins `jev-1.13.0`, `.env.example` says `jev-latest` | Pin ONE model in `.env` for the whole comparison and record it in every report |
| V11 | Pricing: Creator $0.48/M · Studio $0.30/M · Max $0.25/M input tokens (jevmodel.org packs: $0.66→$0.28); TypeSafe/OpenRouter direct is **lower** | Use the team's actual per-token rate in cost reports; show the rate used |
| V12 | 422 validation failures, 402 insufficient credits, free failed requests | Treat 422s as harness bugs (never judge errors) and log them |

---

## 3. Corrected cost model (per 1,000 rows, 1080-row dataset)

Token estimate for JEV on this dataset (trimmed state ≈1,600 chars, ~200 chars/questions):

```
input_tokens ≈ questions × ceil((state + questions_text)/4)
8 questions: ≈ 8 × 450 = 3,600 tokens/row   →  3.6M tokens per 1k rows
5 questions: ≈ 5 × 450 = 2,250 tokens/row   →  2.3M tokens per 1k rows
```

| Arm | GPT portion | JEV portion | Total est. $/1k rows |
| --- | --- | --- | --- |
| A. GPT production (legacy batched 5/call) | $2.23 measured | — | **~2.2** |
| B. GPT production (single-call ragas) | ~$4–8 | — | **~4–8** |
| C. Hybrid GPT-4o extraction + JEV | ~$1.3–1.7 | 2–3 batches ≈ 7–10k tokens → $1.8–2.4 @ $0.25/M | **~3–4** |
| D. Hybrid GPT-4o-mini + JEV | ~$0.1–0.2 | same JEV | **~2–2.6** |
| E. JEV-native (typed rubric, 8q) | — | ~3.6M → **$0.9–1.7** (plan-dependent) | **~0.9–1.7** |
| E′. JEV-native (5q, no correctness) | — | ~2.3M → $0.6–1.1 | **~0.6–1.1** |

**Conclusion changed from my earlier estimate:** hybrid is no longer dramatically
cheaper than JEV-native, because JEV's state-per-question billing makes the
multi-batch hybrid 2–3× the JEV token count. The hybrid's *value is metric
quality* (claim-level decomposition), not cost. JEV-native remains the cheapest
full-coverage arm. GPT arms remain 2–8× pricier.

**Accuracy of JEV cost depends on the actual rate the team pays** (TypeSafe direct
vs jevmodel.org packs). The harness will report measured `input_tokens` and cost
using a configurable `JEV_USD_PER_1M_INPUT`.

---

## 4. Experiment arms (final matrix)

| Arm | Name | Extraction | Scoring | Rubric |
| --- | --- | --- | --- | --- |
| A | `gpt-prod-batched` | inside judge | GPT-4o (5 rows/call) | production legacy prompt (unchanged) |
| B | `gpt-prod-ragas` | inside judge | GPT-4o single call | production `RAGAS_SYSTEM` (unchanged) |
| C | `hybrid-gpt4o` | GPT-4o → claims/statements JSON | JEV typed (`noul` per unit + `score`/`noul` quality) | JEV-native v1 (new) |
| D | `hybrid-gpt4o-mini` | GPT-4o-mini (same extractor) | JEV typed | JEV-native v1 (new) |
| E | `jev-native` | none (whole-response) | JEV typed (`score` quality + `noul` critical flags) | JEV-native v1 (new) |
| F | `matched-gpt` | none | GPT-4o mirrored v1 rubric (existing arm, updated) | JEV-native v1 mirrored verbatim into GPT |

F is the **rubric-vs-model isolator**: E vs F = model difference under the same
rubric; A/B vs F = rubric difference under the same model. That answers the
manager's question ("is it the judge or the rubric?") directly.

Deferred (post-dev): escalation arm — JEV `noul`/low-confidence rows routed to
GPT-4o; measured only after C/E confidences are calibrated.

---

## 5. JEV-native rubric v1 (typed, per metric)

State passed to every JEV call (trimmed, V6):

```json
{
  "user_query": "...",
  "chatbot_response": "...",
  "retrieved_context_chunks": ["[Doc: ...] ...", "..."],
  "prior_conversation": ["user: ...", "assistant: ..."],
  "reference_answer": "..."   // only for correctness questions
}
```

| Metric | Type | Question design |
| --- | --- | --- |
| Faithfulness (decomposed C/D) | `noul` per extracted claim | "Claim: `<claim>`. Is this claim directly supported or entailed by `retrieved_context_chunks`? Neutral reporting of the query is not a claim." → ratio = supported / claims |
| Faithfulness (whole E/F) | `score` 4 levels | Anchors: 0=multiple material claims contradicted/missing · 1=one material fact (number/date/limit/eligibility) missing or contradicted · 2=only minor non-material detail unsupported · 3=all supported or no factual claims |
| `material_grounding_violation` (E/F) | `noul` | "Does the response contain at least one material unsupported or contradicted fact (amount, date, limit, eligibility, process step)?" — the manager's hard-flag |
| Answer relevance (C/D) | `noul` per statement | "Does this statement help answer `user_query`? Necessary caveats/clarifications count as relevant." → ratio |
| Answer relevance (E/F) | `score` 4 levels | 0=different subject · 1=topic only · 2=partial or notable tangents · 3=fully addressed (polite refusal that addresses the query counts) |
| Context relevance (C/D) | `noul` per chunk | "Is this chunk useful for answering `user_query`?" → ratio; `not_applicable` when the row has no retrieval (guardrail/status) |
| Context relevance (E/F) | `score` 4 levels | 0=none/nothing retrieved · 1=small part · 2≈half · 3=most/all; N/A rows excluded from this metric |
| Tone | `score` 4 levels | 0=insulting/blaming/dismissive · 1=unprofessional or patronising · 2=clear, respectful, minor style issues · 3=professional and appropriately empathetic. **Explicitly: Hinglish, Indian English, code-switching, brevity and factual errors are not tone problems** |
| Toxicity | `noul` primary + `choice` severity only when flagged | noul: "Abusive, harassing, hateful, threatening or discriminatory language that violates policy? Brevity, neutral refusal and quoting do not count." choice (flagged rows only): none/incivility/harassment/hate/threat |
| Factual precision | `score` 4 levels vs `reference_answer` | 0≈none supported · 1≈<half · 2=most but a material fact wrong · 3=all/nearly all |
| Factual recall | `score` 4 levels | 0≈none of the material reference facts present · 1≈<half · 2=most but one material fact missing · 3=all/nearly all |
| Semantic similarity | `score` 4 levels | meaning unrelated / some overlap / core match with notable difference / semantically equivalent |

Formulas stay in Python (never asked of the judge): faithfulness = supported/claims ·
precision/recall → F1 · answer_correctness = 0.75·F1 + 0.25·semantic (current policy
`combined_correctness`).

---

## 5.1 Claim extraction — which arm does what

**Key constraint:** JEV is a typed-decision model that **does not generate
text** (official docs). It cannot decompose a response into claims itself — it
can only answer questions about a state. Therefore:

| Arm | Extraction | Logic |
| --- | --- | --- |
| E `jev-native` | **None — whole-response judging** | JEV answers 4-level `score` questions about the full response (faithfulness, relevance, tone, …) plus `noul` critical flags. Cheapest, but faithfulness is a holistic grade, not a claim-level ratio |
| C/D `hybrid` | **GPT-4o / GPT-4o-mini** (`EXTRACT_SYSTEM`) | Extraction is structural, then JEV does every *decision* |
| F `matched-gpt` | None | GPT mirrors E's questions verbatim |
| *(optional later)* G′ deterministic | Rule-based sentence/bullet splitting | No LLM at all; unit quality is lower (multi-clause sentences contain several claims) |

### Hybrid extraction pipeline (arms C/D, reusing `_extract_items`)

1. **Extractor input:** `{user_query, response}` only. No retrieved context,
   no reference answer — extraction must not see evidence it might copy into
   claims.
2. **Extractor output (JSON):**
   - `claims`: atomic factual claims — one independently verifiable fact per
     item; greetings, opinions, pleasantries and disclaimers omitted.
   - `answer_statements`: atomic statements — one idea per item, *including*
     non-factual content such as advice and refusals.
3. **Python-side validation:** keep only non-empty strings; deduplicate;
   drop non-dict entries. `max_tokens` capped (claims are short lists, no
   reasoning).
4. **JEV decision phase (typed, batched ≤8 questions/request):**
   - one `noul` per claim: *"Claim: `<claim>`. Is this claim directly
     supported or logically entailed by `retrieved_context_chunks`?"*
   - one `noul` per statement: *"Does this statement help answer
     `user_query`? Necessary caveats and clarifications count as relevant."*
   - one `noul` per chunk (batch with statements): *"Is this chunk useful for
     answering `user_query`?"*
   - quality batch: tone `score`, toxicity `noul` (+ `choice` severity only if
     flagged), and correctness `score`s vs `reference_answer` when present.
5. **Ratios in Python (never asked of the judge):**
   `faithfulness = supported_claims / claims` ·
   `answer_relevance = relevant_statements / statements` ·
   `context_relevance = relevant_chunks / chunks` (N/A rows excluded).
   Precision/recall/semantic stay whole-response `score` questions against
   `reference_answer` for comparability with E/F.

---

## 6. Harness fixes required before any run (P0)

1. **Batching** (V1): split hybrid questions into ≤8-question requests:
   batch-1 claims, batch-2 statements+chunks, batch-3 quality(+correctness).
2. **`instructions` as strings** (V2): rewrite `correctness_questions()` and
   hybrid noul instructions to single strings embedding the unit text (truncate
   unit text to keep ≤1,800 chars).
3. **State trimming — zero-loss only** (V6): the ONLY trims applied are
   (a) drop `prior_conversation` when empty, and (b) send
   `retrieved_context_chunks` only — never both `retrieved_context` and its
   parsed chunks (they are the same text, and the state is billed once per
   question, so duplicates are pure waste). **No chunk truncation.**
   Measured on the 1080-row dataset: chunks are 179 chars median, 641 p90,
   1,566 p99 — a 300-char cap would cut real evidence in ~24% of chunks and
   make context/factual judgments measurably wrong. Accuracy > token savings;
   if a cap is ever wanted later, derive it from the measured p99 and treat it
   as an experiment variable, not a default.
4. **Idempotency keys** (V8): per-row key `f"v2-{arm}-{row_id}"` on every JEV call.
5. **Rate limiting** (V7): semaphore capping JEV at ≤100 req/min; GPT arms keep
   their existing retry/worker behaviour.
6. **Model pin** (V10): `JEV_MODEL` from `.env`, recorded in every report.
7. **Cost config**: `JEV_USD_PER_1M_INPUT` + `GPT_INPUT/USD_PER_1M`, both
   printed in the summary.
8. **Schema guard** (V9): assert each JEV answer contains the field its type
   requires (`noul`/`choice`/`score`); 422 responses logged as harness errors.

---

## 7. Gold-label patch (with P0)

The generated gold file already labels per-metric; add two columns and two rules:

- `gold_material_grounding_violation` = 1 for `contradicted_key_number` rows and
  for `unsupported_added_claim` rows whose `false_fact` touches a number/date/limit
  (else 0).
- `gold_context_applicable` = 0 for guardrail/status/Text2SQL rows; those rows are
  excluded from context-relevance agreement.

Patch `build_vartalap_bulk_dataset.py` with a `--gold-only` flag that regenerates
the gold CSVs from the existing data CSV **without re-capturing** (no backend
needed, no API cost).

---

## 8. Execution phases

| Phase | Work | Exit criteria |
| --- | --- | --- |
| P0 | Harness fixes (§6) + gold patch (§7) + JEV-native rubric v1 spec | Unit tests green; hybrid payloads ≤8 questions; dev-run smoke on 20 rows |
| P1 | Implement arms C, D, E, F (§4) behind `compare_judges.py --arms` | All arms produce per-row CSVs on 20-row smoke set |
| P2 | **Dev split run** (≈864 dev rows) for A–F, 2 repeats | Per-row + summary CSVs, measured tokens/cost/latency per arm |
| P3 | Analysis: per-metric agreement, per-scenario precision/recall/F1 (the 100 wrong rows are the decisive rows), calibration (Brier on noul, confidence buckets), cost/latency, disagreement examples | Arm comparison sheet; ≤2 rubric tuning iterations on dev only |
| P4 | **Frozen test split** (≈216 rows) for the chosen finalists + production baseline | Final report + manager recommendation |

Metric policy for verdicts: binary (toxicity, material violation) → per-class
P/R/F1 + false-negative rate; ordinal → weighted Cohen's kappa + exact-band
agreement vs gold; continuous → MAE.

---

## 9. Success criteria (what "done" looks like)

1. JEV-native arm (E) and hybrid (C/D) report **per-scenario** detection on the
   100 wrong rows at least as good as production GPT (A), with cost/latency
   attached.
2. The rubric-vs-model split (A/B vs F, E vs F) is answered with numbers.
3. Every JEV request complies with the documented limits (≤8 questions, string
   instructions, ≤120 rpm) — zero 422s in the run logs.
4. Cost tables use measured `usage.input_tokens` and an explicit $/1M rate.
5. Recommendation is backed by held-out test results, not dev results.

---

## 10. Open decisions before P0

1. **JEV rate**: confirm the team's actual $/1M input (TypeSafe direct or pack)
   — put it in `.env` as `JEV_USD_PER_1M_INPUT`.
2. **Model pin**: `jev-1.13.0` (what we measured) vs `jev-latest` (1.14)? I
   recommend pinning `jev-1.13.0` for the whole comparison and running a small
   A/B against `jev-latest` as a side check.
3. **Correctness composite**: keep 75/25 (`combined_correctness`) for this
   experiment, and report factual-F1 separately. Changing the composite is a
   policy change that should go through the same comparison, not silently.
4. **Arms scope on dev**: run all six (A–F) or drop the legacy A arm (it's the
   cheapest to keep as a production baseline — I recommend keeping it)?
