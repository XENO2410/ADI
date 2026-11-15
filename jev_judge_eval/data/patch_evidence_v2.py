"""Evidence-routing patch (additive): build `*_v2ev.csv` dataset variants.

Reads the existing 1080-row data CSV + gold CSV and writes `..._v2ev.csv` and
`..._gold_v2ev.csv` in which:

    * text2sql rows get the mock DB snapshot as retrieved context (the evidence
      the Text2SQL tool actually worked with), instead of the placeholder.
    * status_api / status_db rows get a deterministic mock status payload as
      context, and rows whose gt-mode response is empty get a deterministic
      mock response so answer-relevance judgments are meaningful.

All other rows, all captured pipeline fields (ADI Captured Answer, MLflow ids,
latency, events), row order, row ids and the original gold columns are
preserved byte-for-byte except the two context columns above. The original
CSVs are never modified.

Usage:
    python data/patch_evidence_v2.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_CSV = HERE / "vartalap_bulk_360_sessions_1080_queries.csv"
GOLD_CSV = HERE / "vartalap_bulk_360_sessions_1080_queries_gold.csv"
DATA_V2 = HERE / "vartalap_bulk_360_sessions_1080_queries_v2ev.csv"
GOLD_V2 = HERE / "vartalap_bulk_360_sessions_1080_queries_gold_v2ev.csv"

# Mirror of the mock SQLite seed in backend/app/tools/text2sql.py — this is the
# evidence the Text2SQL tool ran against.
DB_SNAPSHOT = (
    "[Text2SQL: mock-db customers] C001 Aarav Sharma RETAIL Mumbai-Fort 2024-05-01; "
    "C002 Priya Iyer RETAIL Bangalore-MG 2023-11-12; "
    "C003 Kunal Verma SME Delhi-CP 2022-02-18; "
    "C004 Neha Kapoor CORPORATE Mumbai-BKC 2021-07-30; "
    "C005 Rahul Menon RETAIL Kochi-MG 2025-01-04.\n"
    "[Text2SQL: mock-db accounts] A101 C001 SAVINGS 154320.75 2024-05-02 ACTIVE; "
    "A102 C002 SAVINGS 87210.10 2023-11-15 ACTIVE; "
    "A103 C002 CREDIT_CARD -12450.00 2024-03-20 ACTIVE; "
    "A104 C003 CURRENT 9820500.00 2022-02-25 ACTIVE; "
    "A105 C003 LOAN -1500000.00 2023-08-11 ACTIVE; "
    "A106 C004 CURRENT 45230000.00 2021-08-04 ACTIVE; "
    "A107 C005 SAVINGS 2100.50 2025-01-05 DORMANT.\n"
    "[Text2SQL: mock-db transactions] T0001 A101 2026-08-20 -1200.00 UPI DEBIT; "
    "T0002 A101 2026-08-22 40000.00 NEFT CREDIT; "
    "T0003 A102 2026-08-19 -560.00 POS DEBIT; "
    "T0004 A104 2026-08-21 -250000.00 NEFT DEBIT; "
    "T0005 A106 2026-08-23 1500000.00 NEFT CREDIT; "
    "T0006 A103 2026-08-24 -3450.00 POS DEBIT."
)


def _mock_status_response(use_case: str, query: str) -> str:
    if use_case == "status_db":
        return ("[mock status DB] Deterministic pseudo-data (Finacle/Tradax stand-in): "
                f"the record referenced in '{query[:80]}' shows state ACTIVE with the "
                "last work step completed. This is synthetic mock output, not a real "
                "core-banking lookup.")
    return ("[mock status API] Deterministic pseudo-data (Unidesk/PrimeCTL stand-in): "
            f"the ticket referenced in '{query[:80]}' is In Progress with SLA on track. "
            "This is synthetic mock output, not a real ESB call.")


def main() -> None:
    with DATA_CSV.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with GOLD_CSV.open(encoding="utf-8-sig", newline="") as stream:
        gold = list(csv.DictReader(stream))

    data_fields = list(rows[0].keys())
    gold_fields = list(gold[0].keys())
    changed_ctx = changed_resp = 0
    for row in rows:
        use_case = (row.get("Use case Tagged by ADI") or "").strip()
        if use_case == "text2sql":
            row["Content Retrieved by ADI"] = DB_SNAPSHOT
            changed_ctx += 1
        elif use_case in ("status_api", "status_db"):
            query = row.get("User Query") or ""
            row["Content Retrieved by ADI"] = _mock_status_response(use_case, query)
            changed_ctx += 1
            if not (row.get("Response by ADI") or "").strip():
                row["Response by ADI"] = _mock_status_response(use_case, query)
                changed_resp += 1

    if len(rows) != 1080 or len(gold) != 1080:
        raise SystemExit(f"Expected 1080 rows; got {len(rows)} data / {len(gold)} gold.")

    with DATA_V2.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data_fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    with GOLD_V2.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=gold_fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(gold)
    print(f"Wrote {DATA_V2.name}: context patched on {changed_ctx} rows, "
          f"mock response filled on {changed_resp} rows.")
    print(f"Wrote {GOLD_V2.name} (labels unchanged, same row order).")


if __name__ == "__main__":
    main()
