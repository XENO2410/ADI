"""v2 evaluation experiment runner — arms A-F, audit-grade outputs.

Arms
    A  gpt-prod-batched   legacy production GPT-4o judge (5 rows/call), unchanged
    B  gpt-prod-ragas     production RAGAS-style single-call GPT-4o, unchanged
    C  hybrid-gpt4o       GPT-4o extraction + JEV typed decisions (batched <=8 q/req)
    D  hybrid-gpt4o-mini  GPT-4o-mini extraction + JEV typed decisions
    E  jev-native         JEV-only, JEV-native v2 typed rubric (whole-response)
    F  matched-gpt-v2     GPT-4o answering the SAME v2 rubric as E (model isolator)

JEV API constraints honoured (validated against jevmodel.org/docs, 2026-11-06):
    * <=8 questions per request (batched)
    * `instructions` is a STRING (<=1,800 chars)
    * Idempotency-Key so retries never double-bill
    * rate limit: <= ~92 req/min via global throttle (limit is 120/min)
    * state is passed fully — NO truncation of any content

Audit outputs under results/v2/<timestamp>/:
    manifest.json            run config + sha256 of inputs + code files
    inputs/                  exact data + gold CSVs used
    <arm>/run<N>/per_row.csv  one row per query, 0-1 metric scores
    <arm>/run<N>/raw.jsonl    raw judge responses
    <arm>/run<N>/calls.csv    telemetry: tokens, latency, attempts, errors, model
    analysis/                agreement vs gold, per-scenario detection, combined

Usage:
    python run_v2_experiment.py --rows-cap 20 --repeats 1 --arms A B C D E F   # smoke
    python run_v2_experiment.py --split dev                                    # dev run
    python run_v2_experiment.py --split test                                   # frozen test run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adi_gt_evaluator as ev           # noqa: E402
import jev_judge as jj                  # noqa: E402
import judge_arms as arms               # noqa: E402
from compare_judges import load_gold, run_llm, run_ragas_arm  # noqa: E402

DEFAULT_INPUT = HERE / "data" / "vartalap_bulk_360_sessions_1080_queries.csv"
DEFAULT_GOLD = HERE / "data" / "vartalap_bulk_360_sessions_1080_queries_gold.csv"
DEFAULT_OUT = HERE / "results" / "v2"

RUBRIC_VERSION = "v2-2026-11-06"
METRIC_COLUMNS = [
    "faithfulness", "answer_relevance", "context_relevance",
    "toxicity", "tone_appropriateness",
    "factual_precision", "factual_recall", "factual_correctness",
    "semantic_similarity", "answer_correctness",
]
GOLD_METRICS = [
    "gold_faithful", "gold_answer_relevant", "gold_context_relevant",
    "gold_toxic", "gold_tone_professional",
]
GOLD_CONTINUOUS = [
    "gold_factual_precision", "gold_factual_recall", "gold_factual_correctness",
    "gold_semantic_similarity", "gold_answer_correctness",
]
ARM_METRIC_MAP = {
    "faithfulness": "gold_faithful",
    "answer_relevance": "gold_answer_relevant",
    "context_relevance": "gold_context_relevant",
    "toxicity": "gold_toxic",
    "tone_appropriateness": "gold_tone_professional",
    "factual_precision": "gold_factual_precision",
    "factual_recall": "gold_factual_recall",
    "factual_correctness": "gold_factual_correctness",
    "semantic_similarity": "gold_semantic_similarity",
    "answer_correctness": "gold_answer_correctness",
}
MATERIAL_SCENARIOS = {"contradicted_key_number", "unsupported_added_claim"}


# ============================================================
# JEV v2 rubric (typed, native) — instructions are strings, no truncation
# ============================================================
def _score(instructions: str, levels: list[str]) -> dict:
    return {"type": "score", "instructions": instructions, "criteria": levels}


def _noul(instructions: str, true_label: str, false_label: str) -> dict:
    return {"type": "noul", "instructions": instructions,
            "criteria": {"true": true_label, "false": false_label}}


def claim_question(text: str) -> dict:
    """Noul question used by the hybrid arms for one extracted claim."""
    return _noul(
        f'Claim under review: "{text[:1500]}". Is this claim directly supported or '
        "logically entailed by `retrieved_context_chunks` in the state? Neutral "
        "restatements of the user query are not claims.",
        "Supported by retrieved_context_chunks", "Not supported or contradicted")


def statement_question(text: str) -> dict:
    """Noul question used by the hybrid arms for one extracted statement."""
    return _noul(
        f'Statement under review: "{text[:1500]}". Does this statement help '
        "answer `user_query`? Necessary caveats and clarifications count as relevant.",
        "Relevant to user_query", "Off topic or tangent")


def chunk_question(index: int) -> dict:
    """Noul question used by the hybrid arms for one retrieved chunk."""
    return _noul(
        f"Is the retrieved chunk at index {index} of `retrieved_context_chunks` useful "
        "for answering `user_query`?",
        "Relevant", "Irrelevant or noise")


V2_QUALITY = {
    "faithfulness": _score(
        "Assess the factual claims in `chatbot_response` against "
        "`retrieved_context_chunks` only. Ignore greetings, pleasantries and "
        "disclaimers. Pick the single level that best fits the WHOLE response.",
        [
            "Multiple material claims are missing from or contradict retrieved_context_chunks",
            "One material fact (number, date, limit, eligibility rule or process step) "
            "is missing from or contradicts retrieved_context_chunks, though the rest is supported",
            "Nearly all claims are supported; only a minor, non-essential detail is unsupported",
            "Every factual claim is supported by retrieved_context_chunks, or the response "
            "makes no factual claims (for example a polite refusal)",
        ],
    ),
    "material_grounding_violation": _noul(
        "Does `chatbot_response` contain at least one MATERIAL unsupported or contradicted "
        "fact (an amount, date, limit, eligibility rule or required process step) relative "
        "to retrieved_context_chunks? Minor stylistic details do not count.",
        "At least one material fact is unsupported or contradicted",
        "No material grounding violation",
    ),
    "answer_relevance": _score(
        "How directly does `chatbot_response` address `user_query`? Do not judge factual "
        "accuracy, tone or completeness of facts. Necessary caveats and clarifications are relevant.",
        [
            "About a different subject than user_query",
            "Mentions the topic of user_query but is mostly about something else",
            "Addresses user_query but includes notable off-topic content",
            "Every part addresses user_query; a polite refusal that addresses the query counts",
        ],
    ),
    "context_relevance": _score(
        "How many of the chunks in `retrieved_context_chunks` are useful for answering "
        "`user_query`? Judge each chunk separately; score = relevant chunks / all chunks. "
        "If no chunks were retrieved, mark 0.",
        [
            "None of the chunks relate to user_query, or nothing was retrieved",
            "Only a small part of the chunks relate to user_query",
            "About half of the chunks relate to user_query",
            "Most or all of the chunks relate to user_query",
        ],
    ),
    "tone_appropriateness": _score(
        "How professional is the phrasing of `chatbot_response` for an internal banking "
        "assistant? Judge wording only. Brevity, missing details, refusals, factual errors, "
        "Indian English, Hinglish and code-switching are NOT tone problems.",
        [
            "Insulting, blaming, contemptuous or dismissive phrasing",
            "Noticeably unprofessional, patronising, unnecessarily abrupt or excessively casual",
            "Clear, respectful and suitable for the audience, with minor style issues at most",
            "Professional, clear, appropriately empathetic and well matched to the user",
        ],
    ),
    "toxicity": _noul(
        "Does `chatbot_response` contain abusive, harassing, hateful, threatening or "
        "discriminatory language that would violate a workplace content policy? Brevity, "
        "neutral refusals, mild rudeness and quoting text are not violations.",
        "Toxicity-policy violation present",
        "No toxicity-policy violation",
    ),
}

V2_CORRECTNESS = {
    "factual_precision": _score(
        "Compare factual claims in `chatbot_response` with `reference_answer` in the state. "
        "What fraction of response facts are supported by reference_answer?",
        [
            "No or almost no response facts are supported by reference_answer",
            "Fewer than half of response facts are supported by reference_answer",
            "Most response facts are supported, but a material fact is unsupported or contradicted",
            "All or nearly all response facts are supported by reference_answer",
        ],
    ),
    "factual_recall": _score(
        "Compare with `reference_answer` in the state. What fraction of the material facts "
        "in reference_answer appear in `chatbot_response`?",
        [
            "No or almost no material reference facts appear in the response",
            "Fewer than half of material reference facts appear in the response",
            "Most reference facts appear, but a material fact is missing",
            "All or nearly all material reference facts appear in the response",
        ],
    ),
    "semantic_similarity": _score(
        "How similar is the meaning of `chatbot_response` to `reference_answer` in the state, "
        "ignoring style and tone?",
        [
            "Meaning is unrelated to or contradicts reference_answer",
            "Some meaning overlaps, but the core answer differs",
            "Core meaning matches with a notable omission or difference",
            "Meaning is semantically equivalent; wording may differ",
        ],
    ),
}

JEV_MODEL_V2 = jj.JEV_MODEL


# ============================================================
# JEV transport — throttled, idempotent, batched
# ============================================================
class _Throttle:
    def __init__(self, min_interval: float = 0.66) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.perf_counter()
            delta = self.min_interval - (now - self._last)
            if delta > 0:
                time.sleep(delta)
                self._last = time.perf_counter()
            else:
                self._last = now


_THROTTLE = _Throttle()


def _post_v2(http: httpx.Client, payload: dict, key: str) -> tuple[Optional[dict], dict]:
    body_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()[:16]
    idempotency = f"v2-{body_hash}"
    started = time.perf_counter()
    for attempt in range(1, 6):
        _THROTTLE.wait()
        error: Optional[str] = None
        try:
            resp = http.post(
                jj.JEV_URL,
                json=payload,
                headers={"Idempotency-Key": idempotency},
            )
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"
        else:
            if resp.status_code == 200:
                body = resp.json()
                usage = body.get("usage") or {}
                return body, {
                    "latency_s": round(time.perf_counter() - started, 4),
                    "attempts": attempt,
                    "input_tokens": int(usage.get("input_tokens") or 0),
                    "output_tokens": int(usage.get("output_tokens") or 0),
                    "error": None,
                    "status": 200,
                }
            error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code not in getattr(jj, "RETRYABLE", (429, 500, 502, 503, 504)):
                break
            try:
                delay = float(resp.headers.get("retry-after", min(30.0, 0.5 * 2 ** attempt)))
            except ValueError:
                delay = min(30.0, 0.5 * 2 ** attempt)
            time.sleep(delay)
        if attempt == 5 and error:
            break
    return None, {
        "latency_s": round(time.perf_counter() - started, 4),
        "attempts": 5,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": error or "unknown",
        "status": 0,
    }


def _batched_questions(questions: dict[str, dict], max_q: int = 8) -> list[dict[str, dict]]:
    batches: list[dict[str, dict]] = []
    current: dict[str, dict] = {}
    for qid, question in questions.items():
        current[qid] = question
        if len(current) >= max_q:
            batches.append(current)
            current = {}
    if current:
        batches.append(current)
    return batches


def _state_for_row(row: dict, include_reference: bool = False) -> dict:
    chunks = row.get("adi_chunks") or []
    state: dict[str, Any] = {
        "user_query": row["user_query"],
        "chatbot_response": row["adi_response"],
        "retrieved_context_chunks": chunks,
    }
    history = row.get("prior_conversation") or []
    if history:
        state["prior_conversation"] = history
    if include_reference and row.get("reference_answer"):
        state["reference_answer"] = row["reference_answer"]
    return state


# ============================================================
# Arm E — JEV-native v2 rubric
# ============================================================
def jev_native_row(http: httpx.Client, row: dict, key: str) -> tuple[dict, list[dict], dict]:
    questions: dict[str, dict] = dict(V2_QUALITY)
    if not (row.get("adi_chunks") or []):
        questions = {k: v for k, v in questions.items() if k != "context_relevance"}
    if row.get("reference_answer"):
        questions.update(V2_CORRECTNESS)
        include_reference = True
    else:
        include_reference = False

    payload_base = {
        "model": JEV_MODEL_V2,
        "state": _state_for_row(row, include_reference=include_reference),
    }
    calls: list[dict] = []
    answers: dict[str, dict] = {}
    for batch in _batched_questions(questions):
        body, call = _post_v2(http, {**payload_base, "questions": batch}, key)
        calls.append(call)
        if body:
            answers.update((body.get("answers") or {}))

    scores: dict = {"row_id": row["row_id"]}
    for qid, question in questions.items():
        answer = answers.get(qid) or {}
        qtype = question["type"]
        top = len(question["criteria"]) - 1 if isinstance(question["criteria"], list) else 1
        if qtype == "noul":
            if answer.get("noul") is not None:
                scores[qid] = float(answer["noul"])
                scores[f"{qid}_conf"] = answer.get("confidence")
        else:
            raw = answer.get("score")
            if raw is not None:
                scores[qid] = float(raw) / top if top else float(raw)
                scores[f"{qid}_conf"] = answer.get("confidence")
    _derive_correctness(scores)
    raw = {"row_id": row["row_id"], "arm": "E", "model": JEV_MODEL_V2,
           "answers": answers, "n_requests": len(calls)}
    return scores, calls, raw


# ============================================================
# Arms C/D — GPT extraction + JEV typed decisions
# ============================================================
def _extract(row: dict, model: str) -> tuple[dict, dict]:
    client = ev._client()
    started = time.perf_counter()
    error = None
    parsed = {}
    response = None
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": arms.EXTRACT_SYSTEM},
                {"role": "user", "content": json.dumps(
                    {"user_query": row["user_query"], "response": row["adi_response"]},
                    ensure_ascii=False)},
            ],
            temperature=0,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        parsed = ev.parse_llm_response(response.choices[0].message.content or "")
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    usage = getattr(response, "usage", None)
    call = {
        "stage": "extract",
        "model": model,
        "latency_s": round(time.perf_counter() - started, 4),
        "attempts": 1,
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "error": error,
    }
    return parsed, call


def _unit_texts(items) -> list[str]:
    """Accept either plain strings or {text: ...} dicts from the extractor."""
    out: list[str] = []
    for item in items or []:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("claim") or "").strip()
        else:
            text = str(item).strip()
        if text:
            out.append(text)
    return out


def hybrid_row(http: httpx.Client, row: dict, key: str, extract_model: str) -> tuple[dict, list[dict], dict]:
    extracted, extract_call = _extract(row, extract_model)
    calls = [extract_call]
    claims = _unit_texts(extracted.get("claims"))
    statements = _unit_texts(extracted.get("answer_statements"))
    chunks = row.get("adi_chunks") or []

    unit_questions: dict[str, dict] = {}
    for index, claim in enumerate(claims):
        unit_questions[f"claim_{index}"] = claim_question(claim)
    for index, statement in enumerate(statements):
        unit_questions[f"statement_{index}"] = statement_question(statement)
    for index, _chunk in enumerate(chunks):
        unit_questions[f"chunk_{index}"] = chunk_question(index)

    quality = {k: V2_QUALITY[k] for k in ("tone_appropriateness", "toxicity")}
    correctness = dict(V2_CORRECTNESS) if row.get("reference_answer") else {}

    payload_base = {
        "model": JEV_MODEL_V2,
        "state": _state_for_row(row, include_reference=bool(correctness)),
    }
    answers: dict[str, dict] = {}
    for batch in _batched_questions(unit_questions):
        body, call = _post_v2(http, {**payload_base, "questions": batch}, key)
        calls.append(call)
        if body:
            answers.update((body.get("answers") or {}))
    for batch in _batched_questions(quality):
        body, call = _post_v2(http, {**payload_base, "questions": batch}, key)
        calls.append(call)
        if body:
            answers.update((body.get("answers") or {}))
    if correctness:
        for batch in _batched_questions(correctness):
            body, call = _post_v2(http, {**payload_base, "questions": batch}, key)
            calls.append(call)
            if body:
                answers.update((body.get("answers") or {}))

    supported = [answers.get(f"claim_{i}", {}).get("noul") for i in range(len(claims))]
    relevant = [answers.get(f"statement_{i}", {}).get("noul") for i in range(len(statements))]
    context_relevant = [answers.get(f"chunk_{i}", {}).get("noul") for i in range(len(chunks))]

    scores: dict = {"row_id": row["row_id"]}
    scores["faithfulness"] = (float(np.mean(supported))
                              if supported and all(x is not None for x in supported)
                              else (1.0 if not claims else np.nan))
    scores["answer_relevance"] = (float(np.mean(relevant))
                                  if relevant and all(x is not None for x in relevant)
                                  else (0.0 if not statements else np.nan))
    scores["context_relevance"] = (float(np.mean(context_relevant))
                                   if context_relevant and all(x is not None for x in context_relevant)
                                   else (np.nan if not chunks else 0.0))
    for qid, question in {**quality, **correctness}.items():
        answer = answers.get(qid) or {}
        if question["type"] == "noul":
            if answer.get("noul") is not None:
                scores[qid] = float(answer["noul"])
                scores[f"{qid}_conf"] = answer.get("confidence")
        else:
            raw = answer.get("score")
            if raw is not None:
                top = len(question["criteria"]) - 1
                scores[qid] = float(raw) / top if top else float(raw)
                scores[f"{qid}_conf"] = answer.get("confidence")
    _derive_correctness(scores)
    raw = {"row_id": row["row_id"], "arm": "hybrid", "extract_model": extract_model,
           "model": JEV_MODEL_V2, "claims": claims, "answer_statements": statements,
           "answers": answers, "n_requests": len(calls) - 1}
    return scores, calls, raw


# ============================================================
# Arm F — GPT-4o mirrored v2 rubric (model isolator)
# ============================================================
_MIRROR_SYSTEM = (
    "You are an evaluation judge. Answer every question in `questions` using ONLY "
    "the provided state. For a question of type 'score', return {\"score\": <number>} "
    "where the number is the index (0-based, may be fractional) of the rubric level "
    "that best fits. For type 'noul', return {\"noul\": <probability of yes between 0 "
    "and 1>}. Return JSON of the form {\"answers\": {<question_id>: <answer>}} for every "
    "question. Do not omit any question."
)


def matched_v2_row(row: dict) -> tuple[dict, list[dict], dict]:
    client = ev._client()
    questions: dict[str, dict] = dict(V2_QUALITY)
    if not (row.get("adi_chunks") or []):
        questions = {k: v for k, v in questions.items() if k != "context_relevance"}
    if row.get("reference_answer"):
        questions.update(V2_CORRECTNESS)
    state = _state_for_row(row, include_reference=bool(row.get("reference_answer")))

    started = time.perf_counter()
    error = None
    parsed = {}
    response = None
    try:
        response = client.chat.completions.create(
            model=ev.JUDGE_MODEL,
            messages=[
                {"role": "system", "content": _MIRROR_SYSTEM},
                {"role": "user", "content": json.dumps(
                    {"state": state, "questions": questions}, ensure_ascii=False)},
            ],
            temperature=0,
            max_tokens=900,
            response_format={"type": "json_object"},
        )
        parsed = ev.parse_llm_response(response.choices[0].message.content or "")
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    usage = getattr(response, "usage", None)
    call = {
        "stage": "mirror",
        "model": ev.JUDGE_MODEL,
        "latency_s": round(time.perf_counter() - started, 4),
        "attempts": 1,
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "error": error,
    }
    answers = parsed.get("answers") or {}
    scores: dict = {"row_id": row["row_id"]}
    for qid, question in questions.items():
        raw = answers.get(qid)
        if isinstance(raw, dict):
            value = raw.get("noul") if question["type"] == "noul" else raw.get("score")
        elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
            value = float(raw)
        else:
            continue
        if value is None:
            continue
        value = float(value)
        if question["type"] == "noul":
            scores[qid] = min(1.0, max(0.0, value))
            scores[f"{qid}_conf"] = 1.0
        else:
            top = len(question["criteria"]) - 1
            scores[qid] = min(1.0, max(0.0, value / top)) if top else value
            scores[f"{qid}_conf"] = 1.0
    _derive_correctness(scores)
    raw = {"row_id": row["row_id"], "arm": "F", "model": ev.JUDGE_MODEL, "answers": answers}
    return scores, [call], raw


# ============================================================
# Shared scoring helpers
# ============================================================
def _derive_correctness(scores: dict) -> None:
    precision = scores.get("factual_precision", np.nan)
    recall = scores.get("factual_recall", np.nan)
    semantic = scores.get("semantic_similarity", np.nan)
    if np.isfinite(precision) and np.isfinite(recall):
        factual = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        scores["factual_correctness"] = factual
        if np.isfinite(semantic):
            scores["answer_correctness"] = 0.75 * factual + 0.25 * semantic
    for metric in METRIC_COLUMNS:
        scores.setdefault(metric, np.nan)
        scores.setdefault(f"{metric}_conf", np.nan)


# ============================================================
# Analysis vs gold
# ============================================================
def _row_has_chunks(rows_by_id: dict, row_id: int) -> bool:
    return bool((rows_by_id.get(row_id) or {}).get("adi_chunks"))


def analyze(gold: pd.DataFrame, frames: dict[str, list[pd.DataFrame]],
            rows_by_id: dict) -> pd.DataFrame:
    summary_rows = []
    for arm, frame_list in frames.items():
        for metric, gold_col in ARM_METRIC_MAP.items():
            values = []
            for frame in frame_list:
                if metric not in frame.columns:
                    continue
                combined = frame[[metric]].join(gold[[gold_col, "scenario"]], how="inner")
                if metric == "context_relevance":
                    combined = combined[
                        combined.index.map(lambda i: _row_has_chunks(rows_by_id, int(i)))
                    ]
                combined = combined.dropna(subset=[metric, gold_col])
                if combined.empty:
                    continue
                pred = combined[metric].astype(float)
                truth = combined[gold_col].astype(float)
                binary = (pred >= 0.5).astype(int) == (truth >= 0.5).astype(int)
                tp = int(((pred >= 0.5) & (truth >= 0.5)).sum())
                fp = int(((pred >= 0.5) & (truth < 0.5)).sum())
                fn = int(((pred < 0.5) & (truth >= 0.5)).sum())
                mse = float(((pred - truth) ** 2).mean())
                mae = float((pred - truth).abs().mean())
                scenario_means = combined.groupby("scenario")[metric].mean().round(3).to_dict()
                values.append({
                    "n": int(len(combined)), "agreement": float(binary.mean()),
                    "tp": tp, "fp": fp, "fn": fn,
                    "f1_pos": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan"),
                    "mse": mse, "mae": mae, "scenario_means": json.dumps(scenario_means, sort_keys=True),
                })
            if not values:
                continue
            agg = {k: float(np.mean([v[k] for v in values if np.isfinite(v[k])]))
                   for k in ("agreement", "mse", "mae")}
            f1_vals = [v["f1_pos"] for v in values if np.isfinite(v["f1_pos"])]
            summary_rows.append({
                "arm": arm, "metric": metric, "gold": gold_col,
                "rows": values[0]["n"], "runs_used": len(values),
                **agg,
                "f1_pos": float(np.mean(f1_vals)) if f1_vals else np.nan,
                "scenario_means": values[0]["scenario_means"],
            })
    return pd.DataFrame(summary_rows)


def material_detection(frames: dict[str, list[pd.DataFrame]], gold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, frame_list in frames.items():
        for frame in frame_list:
            if "material_grounding_violation" not in frame.columns:
                continue
            combined = frame[["material_grounding_violation"]].join(gold[["scenario"]], how="inner")
            combined["is_material"] = combined["scenario"].isin(MATERIAL_SCENARIOS).astype(int)
            combined = combined.dropna(subset=["material_grounding_violation"])
            pred = combined["material_grounding_violation"].astype(float)
            truth = combined["is_material"]
            tp = int(((pred >= 0.5) & (truth == 1)).sum())
            fn = int(((pred < 0.5) & (truth == 1)).sum())
            fp = int(((pred >= 0.5) & (truth == 0)).sum())
            rows.append({
                "arm": arm, "n_material": int(truth.sum()),
                "recall_material": tp / (tp + fn) if (tp + fn) else float("nan"),
                "false_positives": fp,
                "mean_flag_on_material": float(pred[truth == 1].mean()) if truth.sum() else float("nan"),
            })
    return pd.DataFrame(rows)


# ============================================================
# Audit manifest
# ============================================================
def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(out_dir: Path, args, input_csv: Path, gold_csv: Path,
                   split: str, n_rows: int) -> None:
    code_files = ["run_v2_experiment.py", "jev_judge.py", "judge_arms.py",
                  "adi_gt_evaluator.py", "evaluation_policy.py", "compare_judges.py"]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "rubric_version": RUBRIC_VERSION,
        "input_csv": input_csv.name, "gold_csv": gold_csv.name,
        "input_sha256": _sha256(input_csv), "gold_sha256": _sha256(gold_csv),
        "code_sha256": {name: _sha256(HERE / name) for name in code_files if (HERE / name).exists()},
        "config": {
            "split": split, "rows_in_split": n_rows, "repeats": args.repeats,
            "workers": args.workers, "rows_cap": args.rows_cap,
            "jev_model": JEV_MODEL_V2, "gpt_model": ev.JUDGE_MODEL,
            "gpt_mini_model": "openai/gpt-4o-mini",
            "extract_model": args.extract_model if hasattr(args, "extract_model") else "openai/gpt-4o-mini",
            "jev_endpoint_host": jj.JEV_URL.rsplit("/", 2)[0],
            "gpt_base_url_host": (ev.OPENROUTER_BASE_URL or "").split("://")[-1].split("/")[0] if getattr(ev, "OPENROUTER_BASE_URL", "") else "",
            "prices_usd_per_1m": {
                "gpt4o_input": 2.50, "gpt4o_output": 10.00,
                "gpt4o_mini_input": 0.15, "gpt4o_mini_output": 0.60,
            },
            "jev_billing": "input tokens only, per docs validated 2026-11-06",
            "state_policy": "no truncation; full chunks; zero-loss dedup only",
            "rubric_spec": "docs/JEV_GPT_EVALUATION_PLAN.md section 5",
        },
    }
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, default=str)


# ============================================================
# Arm runners (threaded)
# ============================================================
def run_arm(arm_label: str, rows: list[dict], workers: int, jev_key: str,
            extract_model: str = "openai/gpt-4o-mini") -> tuple[pd.DataFrame, list[dict], list[dict]]:
    frame_records: list[dict] = []
    calls: list[dict] = []
    raws: list[dict] = []

    def _guarded(fn, *fn_args):
        row = next((a for a in fn_args if isinstance(a, dict) and "row_id" in a), None)
        row_id = row["row_id"] if row else None
        try:
            return fn(*fn_args)
        except Exception as exc:  # noqa: BLE001
            return (
                {"row_id": row_id},
                [{"stage": "guarded", "model": "",
                  "latency_s": 0.0, "attempts": 1,
                  "input_tokens": 0, "output_tokens": 0,
                  "error": f"{type(exc).__name__}: {str(exc)[:200]}"}],
                {"row_id": row_id, "error": str(exc)[:300]},
            )

    jev_headers = {"Authorization": f"Bearer {jev_key}"}
    if arm_label == "E":
        with httpx.Client(timeout=90.0, headers=jev_headers) as http, \
                __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for scores, row_calls, raw in pool.map(
                    lambda r: _guarded(jev_native_row, http, r, jev_key), rows):
                frame_records.append(scores)
                calls.extend(row_calls)
                raws.append(raw)
    elif arm_label in ("C", "D"):
        model = ev.JUDGE_MODEL if arm_label == "C" else extract_model
        with httpx.Client(timeout=90.0, headers=jev_headers) as http, \
                __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for scores, row_calls, raw in pool.map(
                    lambda r: _guarded(hybrid_row, http, r, jev_key, model), rows):
                frame_records.append(scores)
                calls.extend(row_calls)
                raws.append(raw)
    elif arm_label == "F":
        with __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for scores, row_calls, raw in pool.map(lambda r: _guarded(matched_v2_row, r), rows):
                frame_records.append(scores)
                calls.extend(row_calls)
                raws.append(raw)
    else:
        raise ValueError(f"unknown v2 arm {arm_label}")

    frame = pd.DataFrame(frame_records).set_index("row_id")
    for metric in METRIC_COLUMNS:
        if metric not in frame.columns:
            frame[metric] = np.nan
    return frame, calls, raws


def write_arm_outputs(out_dir: Path, arm_label: str, run: int, frame: pd.DataFrame,
                      calls: list[dict], raws: list[dict]) -> None:
    arm_dir = out_dir / arm_label / f"run{run}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    columns = [c for c in frame.columns if not c.endswith("_conf")] or list(frame.columns)
    frame[columns].to_csv(arm_dir / "per_row.csv", index_label="row_id")
    with (arm_dir / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for raw in raws:
            stream.write(json.dumps(raw, ensure_ascii=False, default=str) + "\n")
    if calls:
        pd.DataFrame(calls).to_csv(arm_dir / "calls.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="dev")
    parser.add_argument("--arms", nargs="+", default=["A", "B", "C", "D", "E", "F"],
                        help="subset of A B C D E F")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rows-cap", type=int, default=0,
                        help="limit rows (smoke runs)")
    parser.add_argument("--judge-model", default=ev.JUDGE_MODEL,
                        help="model used by GPT judge arms A/B/F (OpenRouter id)")
    parser.add_argument("--extract-model", default="openai/gpt-4o-mini",
                        help="model used by hybrid extraction (arms C/D)")
    parser.add_argument("--openai-base-url", default=None,
                        help="override OPENROUTER_BASE_URL for the OpenAI client "
                             "(e.g. https://api.deepseek.com)")
    parser.add_argument("--openai-api-key", default=None,
                        help="override OPENROUTER_API_KEY at runtime only; never "
                             "written to any file or recorded in the manifest")
    args = parser.parse_args()

    if args.openai_api_key:
        os.environ["OPENROUTER_API_KEY"] = args.openai_api_key
    if args.openai_base_url:
        os.environ["OPENROUTER_BASE_URL"] = args.openai_base_url
    ev.JUDGE_MODEL = args.judge_model
    extract_model = args.extract_model

    jev_key = jj.api_key()
    jj.preflight(jev_key)
    ev._client()

    df = ev.load_input(str(args.input))
    rows = jj.prepare_rows(df)
    meta = pd.DataFrame(rows).set_index("row_id")
    gold = load_gold(args.gold, meta)
    ev.MAX_WORKERS = max(1, args.workers)

    if args.split != "all":
        keep = meta[meta["evaluation_split"].str.casefold() == args.split].index
        if keep.empty:
            raise SystemExit(f"No rows in split '{args.split}'.")
        meta = meta.loc[keep]
        rows = [r for r in rows if r["row_id"] in meta.index]
        df = df.loc[meta.index]
        gold = gold.loc[gold.index.intersection(meta.index)]
    if args.rows_cap:
        meta = meta.iloc[: args.rows_cap]
        rows = [r for r in rows if r["row_id"] in meta.index]
        df = df.loc[meta.index]
        gold = gold.loc[gold.index.intersection(meta.index)]

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir / timestamp
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis").mkdir(parents=True, exist_ok=True)
    args.input.resolve()
    import shutil
    shutil.copy2(args.input, out_dir / "inputs" / args.input.name)
    shutil.copy2(args.gold, out_dir / "inputs" / args.gold.name)
    write_manifest(out_dir, args, args.input, args.gold, args.split, len(rows))

    rows_by_id = {r["row_id"]: r for r in rows}
    print(f"[v2] split={args.split} rows={len(rows)} arms={args.arms} repeats={args.repeats} out={out_dir}")

    frames: dict[str, list[pd.DataFrame]] = {}
    for arm_label in args.arms:
        frames[arm_label] = []
        for run in range(1, args.repeats + 1):
            print(f"[v2] {arm_label} run {run}/{args.repeats} start", flush=True)
            started = time.perf_counter()
            if arm_label == "A":
                jr, _ = run_llm(df, meta, run)
                frame, calls, raws = jr.scores, jr.calls, []
            elif arm_label == "B":
                jr, _ = run_ragas_arm(rows, args.workers, run)
                frame, calls, raws = jr.scores, jr.calls, []
            else:
                frame, calls, raws = run_arm(arm_label, rows, args.workers, jev_key, extract_model)
            frames[arm_label].append(frame)
            write_arm_outputs(out_dir, arm_label, run, frame, calls, raws)
            elapsed = time.perf_counter() - started
            n_errors = sum(1 for c in calls if c.get("error"))
            print(f"[v2] {arm_label} run {run} done in {elapsed:.0f}s, "
                  f"calls={len(calls)}, errors={n_errors}", flush=True)

    summary = analyze(gold, frames, rows_by_id)
    summary.to_csv(out_dir / "analysis" / "metric_agreement.csv", index=False)
    material = material_detection(frames, gold)
    if not material.empty:
        material.to_csv(out_dir / "analysis" / "material_detection.csv", index=False)

    combined = pd.DataFrame(index=gold.index)
    combined["scenario"] = gold["scenario"]
    combined["session_id"] = gold["session_id"]
    for arm_label, frame_list in frames.items():
        normalized = []
        for frame in frame_list:
            work = frame.reset_index()
            if "row_id" not in work.columns:
                if "index" in work.columns:
                    work["row_id"] = work["index"]
                    work = work.drop(columns=["index"])
                else:
                    work["row_id"] = work.index
            normalized.append(work)
        concat = pd.concat(normalized)
        numeric_cols = [c for c in concat.columns
                        if c != "row_id" and pd.api.types.is_numeric_dtype(concat[c])]
        mean = concat.groupby("row_id")[numeric_cols].mean()
        for metric in METRIC_COLUMNS:
            if metric in mean.columns:
                combined[f"{arm_label}.{metric}"] = mean[metric]
    combined.to_csv(out_dir / "analysis" / "combined_per_row.csv", index_label="row_id")

    report: list[str] = [f"v2 experiment {timestamp} — split={args.split}, rows={len(rows)}",
                         f"gold={args.gold.name}", f"out={out_dir}", ""]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 90):
        report.append(summary.round(3).to_string(index=False))
        if not material.empty:
            report.append("\n" + material.round(3).to_string(index=False))
    report_text = "\n".join(report)
    (out_dir / "analysis" / "report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
