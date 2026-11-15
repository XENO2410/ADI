"""Convert FULL_DOCUMENTATION.md into a formatted Word document (.docx).

Parses the markdown headings, tables, lists, block quotes and emphasis and
renders them with consistent Word styles (Aptos body, blue headings, styled
tables). No API calls or credentials.

Usage:
    python build_final_docx.py
Output:
    results/v2/FULL_DOCUMENTATION.docx
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC_MD = HERE / "results" / "v2" / "FULL_DOCUMENTATION.md"
OUT_DOCX = HERE / "results" / "v2" / "FULL_DOCUMENTATION.docx"

INK = RGBColor(0x17, 0x21, 0x2B)
MUTED = RGBColor(0x52, 0x61, 0x70)
BLUE = RGBColor(0x25, 0x63, 0xEB)
TEAL = RGBColor(0x00, 0x7F, 0x78)
LIGHT_BLUE = "EFF6FF"
LIGHT_GREY = "F4F6F8"


def set_cell_shading(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_runs(paragraph, text: str, base_size: float = 10.5, color=INK) -> None:
    """Add runs with basic **bold** and `code` formatting."""
    for token in re.split(r"(\*\*.*?\*\*|`.*?`)", text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(base_size - 0.5)
            run.font.color.rgb = TEAL
        else:
            run = paragraph.add_run(token)
        run.font.name = "Aptos"
        run.font.size = Pt(base_size)
        if run.font.color.rgb is None:
            run.font.color.rgb = color


def add_table(doc, headers, rows) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        run = paragraph.add_run(header.replace("\\|", "|"))
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(cell, "2563EB")
    for row_index, row in enumerate(rows):
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ""
            paragraph = cells[index].paragraphs[0]
            add_runs(paragraph, value.replace("\\|", "|"), base_size=9.5)
            if index == 0:
                for run in paragraph.runs:
                    run.bold = True
            set_cell_shading(cells[index], LIGHT_GREY if row_index % 2 else "FFFFFF")


def parse_table(lines: list[str]):
    """Lines starting with | form one markdown table; returns rows or None."""
    if not lines or not lines[0].startswith("|"):
        return None
    cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    return cells


def build() -> None:
    source = SRC_MD.read_text(encoding="utf-8")
    lines = source.splitlines()

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK

    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        # headings
        if stripped.startswith("### "):
            heading = doc.add_heading(stripped[4:], level=3)
            for run in heading.runs:
                run.font.color.rgb = TEAL
                run.font.size = Pt(12)
            index += 1
            continue
        if stripped.startswith("## "):
            heading = doc.add_heading(stripped[3:], level=2)
            for run in heading.runs:
                run.font.color.rgb = BLUE
                run.font.size = Pt(14)
            index += 1
            continue
        if stripped.startswith("# "):
            title = doc.add_heading(stripped[2:], level=1)
            for run in title.runs:
                run.font.color.rgb = BLUE
                run.font.size = Pt(20)
            index += 1
            continue

        # horizontal rule
        if stripped == "---":
            index += 1
            continue

        # block quote
        if stripped.startswith(">"):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Inches(0.25)
            add_runs(paragraph, stripped.lstrip("> ").strip(), base_size=10, color=MUTED)
            for run in paragraph.runs:
                run.italic = True
            index += 1
            continue

        # tables
        table_lines = []
        while index < len(lines) and lines[index].strip().startswith("|"):
            table_lines.append(lines[index].strip())
            index += 1
        if table_lines:
            if len(table_lines) >= 2 and set(table_lines[1].strip()) <= {"|", "-", ":", " "}:
                table_lines = [table_lines[0]] + table_lines[2:]
            cells = [[c.strip() for c in l.strip().strip("|").split("|")] for l in table_lines]
            add_table(doc, cells[0], cells[1:])
            continue

        # bullet list
        if stripped.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            add_runs(paragraph, stripped[2:])
            index += 1
            continue
        if re.match(r"^\d+\.\s", stripped):
            paragraph = doc.add_paragraph(style="List Number")
            add_runs(paragraph, re.sub(r"^\d+\.\s", "", stripped))
            index += 1
            continue

        # bold lead line (e.g., **1. Background & objective**)
        paragraph = doc.add_paragraph()
        if stripped.startswith("**") and "**" in stripped[2:]:
            lead, rest = stripped[2:].split("**", 1)
            run = paragraph.add_run(lead)
            run.bold = True
            run.font.size = Pt(11)
            run.font.color.rgb = INK
            if rest.strip():
                add_runs(paragraph, rest)
        else:
            add_runs(paragraph, stripped)
        index += 1

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Wrote {OUT_DOCX}")


if __name__ == "__main__":
    build()
