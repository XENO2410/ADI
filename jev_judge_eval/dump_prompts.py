"""Dump every prompt and rubric used by the evaluation arms into one file set.

Writes results/v2/PROMPTS_AND_RUBRICS.json (machine-readable, audit) and
results/v2/PROMPTS_AND_RUBRICS.md (human-readable). Everything is extracted
from the live code constants, so this stays in sync with the implementation.

Usage:
    python dump_prompts.py
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adi_gt_evaluator as ev           # noqa: E402
import jev_judge as jj                  # noqa: E402
import judge_arms as arms               # noqa: E402
import evaluation_policy as policy      # noqa: E402
import run_v2_experiment as v2          # noqa: E402

OUT_JSON = HERE / "results" / "v2" / "PROMPTS_AND_RUBRICS.json"
OUT_MD = HERE / "results" / "v2" / "PROMPTS_AND_RUBRICS.md"


def _src(func) -> str:
    return inspect.getsource(func).strip()


DUMP: dict = {
    "meta": {
        "rubric_version": v2.RUBRIC_VERSION,
        "generated_from": {
            "adi_gt_evaluator.py": "arm A (legacy production batched GPT judge)",
            "judge_arms.py": "arm B (production ragas prompt) + legacy matched/hybrid templates",
            "run_v2_experiment.py": "v2 arms C/D/E/F rubrics",
            "jev_judge.py": "legacy JEV v1 rubric",
        },
        "experiment_arms": {
            "A": "gpt-prod-batched (production legacy prompt, 5 rows/call)",
            "B": "gpt-prod-ragas (production RAGAS-style single-call prompt)",
            "C": "hybrid: GPT extraction + JEV typed decisions (batched <=8 q/req)",
            "D": "hybrid-mini: same as C with cheaper extraction model",
            "E": "jev-native: JEV-only with v2 typed rubric",
            "F": "matched-v2: GPT answering the SAME v2 rubric as E",
        },
    },
    "arm_A_production_legacy": {
        "model": ev.JUDGE_MODEL,
        "notes": "Batched 5 rows per call. User prompt is built by "
                 "build_metrics_prompt / build_correctness_prompt.",
        "SYSTEM_PROMPT_METRICS": ev.SYSTEM_PROMPT_METRICS,
        "SYSTEM_PROMPT_CORRECTNESS": ev.SYSTEM_PROMPT_CORRECTNESS,
        "build_metrics_prompt_source": _src(ev.build_metrics_prompt),
        "build_correctness_prompt_source": _src(ev.build_correctness_prompt),
    },
    "arm_B_production_ragas": {
        "model": ev.JUDGE_MODEL,
        "RAGAS_SYSTEM": arms.RAGAS_SYSTEM,
        "user_prompt_builder_source": _src(arms._ragas_user_prompt),
    },
    "arms_C_D_hybrid": {
        "extractor": {
            "model": "(configurable: --extract-model)",
            "EXTRACT_SYSTEM": arms.EXTRACT_SYSTEM,
            "user_payload": '{"user_query": ..., "response": ...}  — response only; '
                            "no retrieved context or reference answer",
            "output_schema": '{"claims": ["plain strings"], "answer_statements": ["plain strings"]}',
            "max_tokens": 700,
            "temperature": 0,
            "response_format": '{"type": "json_object"}',
        },
        "jev_decision": {
            "model": jj.JEV_MODEL,
            "batching": "<=8 questions per request; claims batch, statements+chunks batch, "
                        "quality batch, correctness batch",
            "claim_question": v2.claim_question("<claim text>"),
            "statement_question": v2.statement_question("<statement text>"),
            "chunk_question": v2.chunk_question("<index>"),
            "quality_batch": {k: v2.V2_QUALITY[k] for k in ("tone_appropriateness", "toxicity")},
            "correctness_batch": dict(v2.V2_CORRECTNESS),
            "aggregation": {
                "faithfulness": "mean(noul per claim); 1.0 when no claims",
                "answer_relevance": "mean(noul per statement); 0.0 when no statements",
                "context_relevance": "mean(noul per chunk); NaN when no chunks",
                "factual_correctness": "2PR/(P+R)",
                "answer_correctness": "0.75*factual_correctness + 0.25*semantic_similarity",
            },
        },
    },
    "arm_E_jev_native_v2": {
        "model": jj.JEV_MODEL,
        "batching": "quality batch (6 questions) + correctness batch (3 questions)",
        "state": '{"user_query","chatbot_response","retrieved_context_chunks",'
                 '"prior_conversation" (if any),"reference_answer" (correctness batch only)}',
        "V2_QUALITY": dict(v2.V2_QUALITY),
        "V2_CORRECTNESS": dict(v2.V2_CORRECTNESS),
        "scoring": "score questions normalized score/(levels-1); noul used as P(yes)",
    },
    "arm_F_matched_v2": {
        "model": ev.JUDGE_MODEL,
        "MIRROR_SYSTEM": v2._MIRROR_SYSTEM,
        "questions": "identical to arm E (V2_QUALITY + V2_CORRECTNESS, mirrored)",
    },
    "legacy_jev_v1_rubric": {
        "model": jj.JEV_MODEL,
        "notes": "Superseded by the v2 rubric (arm E). Kept for baseline comparison.",
        "JEV_QUESTIONS": dict(jj.JEV_QUESTIONS),
        "correctness_questions_builder_source": _src(jj.correctness_questions),
        "state": '{"user_query","chatbot_response","retrieved_context",'
                 '"retrieved_context_chunks","prior_conversation"}',
    },
    "legacy_matched_gpt_and_hybrid": {
        "MATCHED_SYSTEM (old matched-gpt)": arms.MATCHED_SYSTEM,
        "old_hybrid_notes": "Superseded: old hybrid built one question per unit in a SINGLE "
                            "request (exceeded JEV's 8-question limit) and passed dict "
                            "instructions. Replaced by arms C/D.",
        "old_hybrid_row_source": _src(arms._hybrid_row),
    },
    "evaluation_policy_thresholds": {
        "METRIC_THRESHOLDS": policy.METRIC_THRESHOLDS,
        "BINARY_SCORE_CUTOFF": policy.BINARY_SCORE_CUTOFF,
        "AGGREGATE_RATES": policy.AGGREGATE_RATES,
        "combined_correctness": "answer_correctness = 0.75*factual_correctness "
                                "+ 0.25*semantic_similarity (combined_correctness)",
    },
}


def _md_question(qid: str, question: dict) -> str:
    lines = [f"**{qid}** — type `{question['type']}`", "", f"> {question['instructions']}", ""]
    criteria = question.get("criteria") or {}
    if isinstance(criteria, dict):
        for key, value in criteria.items():
            lines.append(f"- `{key}`: {value}")
    else:
        for index, level in enumerate(criteria):
            lines.append(f"- level {index}: {level}")
    return "\n".join(lines)


def build_markdown(dump: dict) -> str:
    md: list[str] = ["# Prompts & Rubrics — ADI Evaluation v2", ""]
    md.append(f"Rubric version: `{dump['meta']['rubric_version']}` — auto-generated from code constants.\n")
    md.append("## Arms\n")
    for arm, desc in dump["meta"]["experiment_arms"].items():
        md.append(f"- **{arm}** — {desc}")
    md.append("\n---\n## Arm A — production legacy GPT judge (batched 5 rows/call)\n")
    md.append(f"Model: `{dump['arm_A_production_legacy']['model']}`\n")
    md.append("### System prompt — metrics\n```text\n" + dump["arm_A_production_legacy"]["SYSTEM_PROMPT_METRICS"] + "\n```\n")
    md.append("### System prompt — correctness\n```text\n" + dump["arm_A_production_legacy"]["SYSTEM_PROMPT_CORRECTNESS"] + "\n```\n")
    md.append("### User prompt builders\n```python\n" + dump["arm_A_production_legacy"]["build_metrics_prompt_source"] + "\n\n" + dump["arm_A_production_legacy"]["build_correctness_prompt_source"] + "\n```\n")
    md.append("\n---\n## Arm B — production RAGAS-style single-call GPT judge\n")
    md.append("### System prompt\n```text\n" + dump["arm_B_production_ragas"]["RAGAS_SYSTEM"] + "\n```\n")
    md.append("### User prompt builder\n```python\n" + dump["arm_B_production_ragas"]["user_prompt_builder_source"] + "\n```\n")
    md.append("\n---\n## Arms C/D — hybrid GPT extraction + JEV typed decisions\n")
    ex = dump["arms_C_D_hybrid"]["extractor"]
    md.append("### Extractor prompt (GPT)\n```text\n" + ex["EXTRACT_SYSTEM"] + "\n```\n")
    md.append(f"Extractor payload: `{ex['user_payload']}` · output `{ex['output_schema']}` · max_tokens {ex['max_tokens']} · temperature {ex['temperature']}\n")
    md.append("### JEV decision questions (batched ≤8/request)\n")
    for name, question in dump["arms_C_D_hybrid"]["jev_decision"]["claim_question"].items():
        pass
    md.append(_md_question("claim_n (per claim)", dump["arms_C_D_hybrid"]["jev_decision"]["claim_question"]))
    md.append("")
    md.append(_md_question("statement_n (per statement)", dump["arms_C_D_hybrid"]["jev_decision"]["statement_question"]))
    md.append("")
    md.append(_md_question("chunk_n (per chunk)", dump["arms_C_D_hybrid"]["jev_decision"]["chunk_question"]))
    md.append("")
    for qid, question in dump["arms_C_D_hybrid"]["jev_decision"]["quality_batch"].items():
        md.append(_md_question(qid, question))
    md.append("")
    for qid, question in dump["arms_C_D_hybrid"]["jev_decision"]["correctness_batch"].items():
        md.append(_md_question(qid, question))
    md.append("\n### Aggregation (in Python)\n```text\n" + json.dumps(dump["arms_C_D_hybrid"]["jev_decision"]["aggregation"], indent=2) + "\n```\n")
    md.append("\n---\n## Arm E — JEV-native v2 rubric\n")
    md.append(f"Model: `{dump['arm_E_jev_native_v2']['model']}` · state: `{dump['arm_E_jev_native_v2']['state']}`\n")
    for qid, question in dump["arm_E_jev_native_v2"]["V2_QUALITY"].items():
        md.append(_md_question(qid, question))
        md.append("")
    for qid, question in dump["arm_E_jev_native_v2"]["V2_CORRECTNESS"].items():
        md.append(_md_question(qid, question))
        md.append("")
    md.append("\n---\n## Arm F — matched-v2 GPT (same rubric as E)\n")
    md.append("### System prompt\n```text\n" + dump["arm_F_matched_v2"]["MIRROR_SYSTEM"] + "\n```\n")
    md.append("Questions: identical V2_QUALITY + V2_CORRECTNESS as arm E.\n")
    md.append("\n---\n## Legacy JEV v1 rubric (baseline)\n")
    for qid, question in dump["legacy_jev_v1_rubric"]["JEV_QUESTIONS"].items():
        md.append(_md_question(qid, question))
        md.append("")
    md.append("### correctness_questions builder\n```python\n" + dump["legacy_jev_v1_rubric"]["correctness_questions_builder_source"] + "\n```\n")
    md.append("\n---\n## Evaluation policy thresholds\n```text\n" + json.dumps(dump["evaluation_policy_thresholds"], indent=2) + "\n```\n")
    return "\n".join(md)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(DUMP, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    OUT_MD.write_text(build_markdown(DUMP), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
