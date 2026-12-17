"""report.md -> report.pdf.

Поддерживает: заголовки #..###, абзацы, markdown-таблицы, кодовые блоки ```,
маркированные и нумерованные списки, **жирный** и `code` внутри строки.
Русский — через DejaVuSans (лежит в .venv-cuda/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/).
"""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
    Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "project_report" / "report.md"
PDF_PATH = ROOT / "project_report" / "report.pdf"

# --- Шрифты с кириллицей ---------------------------------------------------
# Ищем DejaVuSans в venv (он есть у matplotlib). Если нет — фолбэк на Helvetica
# (русский тогда не отрисуется, скрипт об этом предупредит).
FONT_CANDIDATES = [
    ROOT / ".venv-cuda/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
    ROOT / ".venv/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf",
    Path("C:/Windows/Fonts/DejaVuSans.ttf"),
]
FONT_BOLD_CANDIDATES = [
    ROOT / ".venv-cuda/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf",
    ROOT / ".venv/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf",
    Path("C:/Windows/Fonts/DejaVuSans-Bold.ttf"),
]

def _register_fonts() -> tuple[str, str, str]:
    for path in FONT_CANDIDATES:
        if path.exists():
            pdfmetrics.registerFont(TTFont("DejaVu", str(path)))
            bold = next((p for p in FONT_BOLD_CANDIDATES if p.exists()), None)
            if bold:
                pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(bold)))
                pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu",
                                              bold="DejaVu-Bold",
                                              italic="DejaVu", boldItalic="DejaVu-Bold")
                return "DejaVu", "DejaVu-Bold", "DejaVu"
            pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu",
                                          bold="DejaVu", italic="DejaVu",
                                          boldItalic="DejaVu")
            print("WARN: не найден DejaVuSans-Bold, жирный будет обычным")
            return "DejaVu", "DejaVu", "DejaVu"
    print("WARN: DejaVuSans.ttf не найден — русский текст в PDF будет пустым!")
    return "Helvetica", "Helvetica-Bold", "Courier"

FONT, FONT_BOLD, FONT_MONO = _register_fonts()

# --- Стили -----------------------------------------------------------------
styles = getSampleStyleSheet()
title_style = ParagraphStyle("Title", parent=styles["Title"], fontName=FONT_BOLD,
    fontSize=20, leading=25, spaceAfter=14, alignment=TA_CENTER,
    textColor=colors.HexColor("#1a365d"))
h1_style = ParagraphStyle("H1", parent=styles["Heading1"], fontName=FONT_BOLD,
    fontSize=15, leading=19, spaceBefore=16, spaceAfter=8,
    textColor=colors.HexColor("#1a365d"))
h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontName=FONT_BOLD,
    fontSize=13, leading=17, spaceBefore=12, spaceAfter=6,
    textColor=colors.HexColor("#2b6cb0"))
h3_style = ParagraphStyle("H3", parent=styles["Heading3"], fontName=FONT_BOLD,
    fontSize=11, leading=14, spaceBefore=10, spaceAfter=4,
    textColor=colors.HexColor("#4a5568"))
body_style = ParagraphStyle("Body", parent=styles["Normal"], fontName=FONT,
    fontSize=9.5, leading=13.5, spaceAfter=4, alignment=TA_LEFT)
quote_style = ParagraphStyle("Quote", parent=body_style, leftIndent=14,
    textColor=colors.HexColor("#4a5568"), borderPadding=4,
    backColor=colors.HexColor("#f7fafc"))
code_style = ParagraphStyle("Code", parent=body_style, fontName=FONT_MONO,
    fontSize=7.5, leading=9.5, backColor=colors.HexColor("#f7fafc"),
    borderPadding=4, borderWidth=0.5, borderColor=colors.HexColor("#e2e8f0"))
cell_style = ParagraphStyle("Cell", parent=body_style, fontSize=8, leading=10)
cell_head_style = ParagraphStyle("CellHead", parent=cell_style,
    fontName=FONT_BOLD, textColor=colors.white)

# --- Инлайн-форматирование -------------------------------------------------
# **bold**, `code`, *italic*. Экранируем XML-спецсимволы ДО замены.
def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"`([^`]+)`",
                  rf'<font name="{FONT_MONO}" color="#b83280">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", rf'<font name="{FONT_BOLD}">\1</font>', text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    return text

# --- Парсер markdown -------------------------------------------------------
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")

def parse_table(lines: list[str]) -> Table:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    header, *body = rows
    data = [[Paragraph(inline(c), cell_head_style) for c in header]]
    data += [[Paragraph(inline(c), cell_style) for c in r] for r in body]
    t = Table(data, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b6cb0")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f7fafc")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t

def build_story(md_text: str) -> list:
    story: list = []
    lines = md_text.splitlines()
    i = 0
    first_h1 = True
    while i < len(lines):
        line = lines[i]

        # fenced code block
        if line.strip().startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            story.append(Preformatted("\n".join(buf), code_style))
            story.append(Spacer(1, 6))
            continue

        # table
        if "|" in line and i + 1 < len(lines) and TABLE_SEP.match(lines[i + 1]):
            tbl_lines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                tbl_lines.append(lines[i]); i += 1
            story.append(parse_table(tbl_lines))
            story.append(Spacer(1, 8))
            continue

        # headings
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line.lstrip("#").strip()
            style = {1: h1_style, 2: h2_style, 3: h3_style}.get(level, h3_style)
            if level == 1 and first_h1:
                story.append(Paragraph(inline(text), title_style))
                first_h1 = False
            else:
                story.append(Paragraph(inline(text), style))
            i += 1
            continue

        # quote
        if line.strip().startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip()); i += 1
            story.append(Paragraph(inline(" ".join(buf)), quote_style))
            story.append(Spacer(1, 6))
            continue

        # lists
        if re.match(r"^\s*([-*]|\d+\.)\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.", line))
            items = []
            while i < len(lines) and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                txt = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])
                items.append(ListItem(Paragraph(inline(txt), body_style),
                                      leftIndent=14))
                i += 1
            story.append(ListFlowable(items,
                bulletType="1" if ordered else "bullet",
                bulletFontName=FONT, bulletFontSize=9,
                leftIndent=12, bulletFormat="%s." if ordered else "•"))
            story.append(Spacer(1, 4))
            continue

        # hr
        if line.strip() in ("---", "***", "___"):
            story.append(Spacer(1, 6))
            i += 1
            continue

        # paragraph (собираем до пустой строки или начала блока)
        buf = []
        while (i < len(lines) and lines[i].strip()
               and not lines[i].startswith("#")
               and not lines[i].strip().startswith("```")
               and not lines[i].strip().startswith(">")
               and not re.match(r"^\s*([-*]|\d+\.)\s+", lines[i])
               and not ("|" in lines[i] and i + 1 < len(lines)
                        and TABLE_SEP.match(lines[i + 1]))):
            buf.append(lines[i].strip()); i += 1
        if buf:
            story.append(Paragraph(inline(" ".join(buf)), body_style))
            story.append(Spacer(1, 4))
            continue

        i += 1
    return story

def main() -> None:
    if not MD_PATH.exists():
        raise SystemExit(f"Нет {MD_PATH}")
    md = MD_PATH.read_text(encoding="utf-8")
    doc = SimpleDocTemplate(
        str(PDF_PATH), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="Kp forecast — project report",
        author="DATA project",
    )
    doc.build(build_story(md))
    print(f"PDF создан: {PDF_PATH}")
    print(f"Размер: {PDF_PATH.stat().st_size / 1024:.0f} KB")

if __name__ == "__main__":
    main()