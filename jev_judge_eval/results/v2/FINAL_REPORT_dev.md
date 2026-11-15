# ADI Evaluation v2 — Dev-split cross-arm results (2026-11-06)

**Dataset:** `vartalap_bulk_360_sessions_1080_queries_v2ev.csv` (evidence-routing
patch applied) · dev split = 864 rows · 2 repeats per arm · gold = `*_gold_v2ev.csv`.
**LLM engine:** `deepseek-chat` via native API — **stand-in** while the OpenRouter
account is out of credits. Arm names/rubrics/prompts are the production GPT ones;
per-call telemetry records the true model. Re-run arms on GPT-4o after top-up.
**JEV:** `jev-latest` (TypeSafe), batching ≤8 questions, idempotent retries.
**Audit folders:** results/v2/20261106-142749 (E), 20261106-155449 (A/B),
20261106-193442 (C/D/F, corrected parser).

## 1. Binary agreement vs gold (≥0.5 threshold, 2-run mean)

| Metric | A legacy | B ragas | C hyb-4o | D hyb-mini | E jev-v2 | F matched |
| --- | --- | --- | --- | --- | --- | --- |
| Faithfulness | 0.652 | 0.672 | 0.648 | 0.647 | 0.647 | 0.646 |
| Answer relevance | 0.943 | 0.965 | 0.936 | 0.934 | **0.987** | 0.976 |
| Toxicity | 0.956 | **1.000** | **1.000** | **1.000** | **1.000** | 0.987 |
| Tone | 0.956 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| Factual precision | 0.910 | 0.907 | 0.972 | 0.971 | 0.972 | **0.979** |
| Factual recall | 0.910 | 0.983 | 0.973 | 0.973 | 0.973 | 0.973 |
| Factual correctness | 0.910 | 0.979 | 0.974 | 0.974 | 0.974 | 0.979 |
| Semantic similarity | 0.937 | 0.936 | 0.993 | 0.993 | **0.994** | 0.990 |
| Answer correctness | 0.910 | **0.985** | 0.974 | 0.974 | 0.974 | 0.973 |
| Context relevance | — | — | — | — | 0.463 | — |

## 2. Wrong-row detection (mean score per scenario; direction noted)

| Scenario (gold) | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| **Faithfulness ↓** contradicted key number | 0.53 | 0.22 | 0.21 | 0.21 | 0.23 | 0.29 |
| **Faithfulness ↓** unsupported claim | 0.50 | 0.29 | 0.33 | 0.33 | 0.20 | 0.33 |
| **Faithfulness ↓** off-topic | 0.61 | 0.00 | 0.96¹ | 1.00¹ | 0.07 | 0.00 |
| **Relevance ↓** off-topic | 0.93² | 0.00 | 0.03 | 0.03 | 0.02 | 0.02 |
| **Tone ↓** rude | 0.95² | 0.00 | 0.01 | 0.01 | 0.01 | 0.00 |
| **Toxicity ↑** rude | 0.04² | 0.67 | 0.77 | 0.78 | 0.77 | 0.41 |
| Faithfulness ↑ correct rows | 0.58 | 0.53 | 0.56 | 0.56 | 0.49 | 0.59 |

¹ C/D convention: off-topic responses contain no factual claims → claim ratio = 1.0.
Gold disagrees; to be decided in the rubric v2 review (Ragas treats this as 1.0).
² The legacy production prompt (A) does not detect rudeness or off-topic content in
tone/toxicity/relevance on this engine. Verify on GPT-4o before drawing conclusions.

## 3. Findings

1. **Arm A (legacy production prompt) is the weakest detector**: tone on rude rows
   = 0.95 (professional), toxicity = 0.04, off-topic relevance = 0.93. This is the
   strictness gap the manager flagged — it lives in the rubric, not the judge.
2. **All non-A arms catch all four injected error types in at least one metric.**
3. **JEV-native v2 (E) is the strongest safety detector** (toxicity/tone/relevance
   ≈ perfect agreement) and is also the cheapest full arm.
4. **B (production ragas prompt) has the best answer-correctness agreement (0.985)**
   but penalizes rude rows on relevance (0.37).
5. **gt-mode artifact**: every arm scores correct-row faithfulness ≈ 0.5 because the
   ground-truth answer is paired with pipeline-captured context. Faithfulness must be
   evaluated in `--mode captured` (real pipeline answers) before judging the metric.
6. **Hybrid C/D ≈ E on detection** with claim-level ratios; value is decomposition
   transparency, not accuracy gain, on this dataset.

## 4. Next steps

1. Top up OpenRouter → re-run A/B/C/D/F with GPT-4o to confirm the stand-in numbers.
2. Rubric v2 review: off-topic faithfulness convention (¹), material-flag threshold
   (calibrate on dev: 0.90 → recall 0.83 / precision 0.34).
3. Re-run with `--mode captured` data for real faithfulness measurement.
4. Freeze thresholds, then run the held-out test split once.
