#!/usr/bin/env python3
"""Build the formatted DOCX report from UGV_Report_Revised.md.

Typographic specification implemented here:
  A4; left margin 1.5 in, others 1 in; Times New Roman 12 pt justified at
  1.5 line spacing with 6 pt after and a 0.5 in first-line indent; chapter
  headings 16 pt bold capitals centred, sections 14 pt bold, subsections
  12 pt bold; figure captions below and table captions above at 10 pt;
  lower-case roman page numbers in the front matter and Arabic from
  Chapter 1; header in the body only.

The table of contents and the lists of figures and tables carry real page
numbers: the document is built, converted with LibreOffice, the pages are
measured, and the build is repeated until pagination stops moving.
"""

import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import (WD_ALIGN_PARAGRAPH, WD_LINE_SPACING,
                            WD_TAB_ALIGNMENT, WD_TAB_LEADER)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "UGV_Report_Revised.md"
OUT = ROOT / "UGV_Report_Formatted.docx"

BODY_FONT = "Times New Roman"
MONO_FONT = "Consolas"
TEXT_WIDTH_CM = 14.65

PPR_AFTER_PBDR = (
    "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
    "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr",
    "w:pPrChange",
)
TBLPR_AFTER_BORDERS = ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook",
                       "w:tblCaption", "w:tblDescription")
TCPR_AFTER_BORDERS = ("w:shd", "w:noWrap", "w:tcMar", "w:textDirection",
                      "w:tcFitText", "w:vAlign", "w:hideMark")


# --------------------------------------------------------------------------
# xml helpers
# --------------------------------------------------------------------------
def insert_in_order(parent, element, successors):
    for tag in successors:
        existing = parent.find(qn(tag))
        if existing is not None:
            existing.addprevious(element)
            return element
    parent.append(element)
    return element


def set_run_font(run, name=BODY_FONT, size=None, bold=None, italic=None,
                 mono=False):
    font_name = MONO_FONT if mono else name
    run.font.name = font_name
    rfonts = run._element.get_or_add_rPr().find(qn("w:rFonts"))
    for attr in ("w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    return run


def add_field(paragraph, instr, placeholder="", size=10):
    run = paragraph.add_run()
    set_run_font(run, size=size)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    text_el = OxmlElement("w:t")
    text_el.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr_el, sep, text_el, end):
        run._r.append(el)
    return run


INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*]+\*)")


def add_inline(paragraph, text, size=12, base_bold=False, base_italic=False,
               mono_size=None):
    for chunk in INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            set_run_font(paragraph.add_run(chunk[2:-2]), size=size, bold=True,
                         italic=base_italic)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            set_run_font(paragraph.add_run(chunk[1:-1]),
                         size=mono_size or size - 1.5, mono=True,
                         bold=base_bold, italic=base_italic)
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            set_run_font(paragraph.add_run(chunk[1:-1]), size=size,
                         italic=True, bold=base_bold)
        else:
            set_run_font(paragraph.add_run(chunk), size=size, bold=base_bold,
                         italic=base_italic)


def set_cell_border(cell, edge, sz=8, color="000000", val="single"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        insert_in_order(tc_pr, borders, TCPR_AFTER_BORDERS)
    el = borders.find(qn("w:" + edge))
    if el is None:
        el = OxmlElement("w:" + edge)
        borders.append(el)
    el.set(qn("w:val"), val)
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), color)


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, sz, val in (("top", 8, "single"), ("bottom", 8, "single"),
                          ("insideH", 4, "single"), ("left", 0, "none"),
                          ("right", 0, "none"), ("insideV", 0, "none")):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    insert_in_order(tbl_pr, borders, TBLPR_AFTER_BORDERS)


def cell_margins(table, left=80, right=80, top=30, bottom=30):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for edge, val in (("left", left), ("right", right), ("top", top), ("bottom", bottom)):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    insert_in_order(tbl_pr, mar, ("w:tblLook", "w:tblCaption", "w:tblDescription"))


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


# --------------------------------------------------------------------------
# document set-up
# --------------------------------------------------------------------------
def build_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    rfonts = normal.element.get_or_add_rPr().find(qn("w:rFonts"))
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)
    pf.first_line_indent = Inches(0.5)
    pf.widow_control = True

    specs = {
        "Heading 1": dict(size=16, before=0, after=12,
                          align=WD_ALIGN_PARAGRAPH.CENTER),
        "Heading 2": dict(size=14, before=14, after=6,
                          align=WD_ALIGN_PARAGRAPH.LEFT),
        "Heading 3": dict(size=12, before=12, after=4,
                          align=WD_ALIGN_PARAGRAPH.LEFT),
    }
    for name, spec in specs.items():
        style = doc.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(spec["size"])
        style.font.bold = True
        style.font.italic = False
        style.font.color.rgb = RGBColor(0, 0, 0)
        rfonts = style.element.get_or_add_rPr().find(qn("w:rFonts"))
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rfonts.set(qn(attr), BODY_FONT)
        pf = style.paragraph_format
        pf.space_before = Pt(spec["before"])
        pf.space_after = Pt(spec["after"])
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.first_line_indent = Inches(0)
        pf.alignment = spec["align"]
        pf.keep_with_next = True

    caption = doc.styles["Caption"]
    caption.font.name = BODY_FONT
    caption.font.size = Pt(10)
    caption.font.italic = False
    caption.font.bold = False
    caption.font.color.rgb = RGBColor(0, 0, 0)
    rfonts = caption.element.get_or_add_rPr().find(qn("w:rFonts"))
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    pf = caption.paragraph_format
    pf.first_line_indent = Inches(0)
    pf.space_before = Pt(8)
    pf.space_after = Pt(6)
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER

    from docx.enum.style import WD_STYLE_TYPE
    for name, indent in (("TOC 1", 0), ("TOC 2", 0.5)):
        if name in [s.name for s in doc.styles]:
            continue
        style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = doc.styles["Normal"]
        style.font.name = BODY_FONT
        style.font.size = Pt(12)
        pf = style.paragraph_format
        pf.first_line_indent = Inches(0)
        pf.left_indent = Inches(indent)
        pf.space_before = Pt(0)
        pf.space_after = Pt(3)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT


def setup_page(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Inches(1.5)
    section.right_margin = Inches(1.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.header_distance = Inches(0.5)
    section.footer_distance = Inches(0.5)


def set_numbering(section, fmt, start=1):
    sect_pr = section._sectPr
    pg = sect_pr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        cols = sect_pr.find(qn("w:cols"))
        if cols is not None:
            cols.addprevious(pg)
        else:
            sect_pr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def footer_page_number(section):
    section.footer.is_linked_to_previous = False
    para = section.footer.paragraphs[0]
    para.text = ""
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.first_line_indent = Inches(0)
    para.paragraph_format.space_after = Pt(0)
    add_field(para, " PAGE \\* MERGEFORMAT ", "1", size=10)


def header_chapter(section):
    section.header.is_linked_to_previous = False
    para = section.header.paragraphs[0]
    para.text = ""
    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    para.paragraph_format.first_line_indent = Inches(0)
    para.paragraph_format.space_after = Pt(0)
    add_field(para, ' STYLEREF "Heading 1" \\* MERGEFORMAT ', "Chapter", size=10)
    p_pr = para._p.get_or_add_pPr()
    borders = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "808080")
    borders.append(bottom)
    insert_in_order(p_pr, borders, PPR_AFTER_PBDR)


# --------------------------------------------------------------------------
# markdown helpers
# --------------------------------------------------------------------------
def is_table_start(lines, i):
    return (lines[i].strip().startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()))


def collect_table(lines, i):
    rows = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        raw = lines[i].strip().strip("|")
        rows.append([c.strip() for c in raw.split("|")])
        i += 1
    header = rows[0]
    body = [r for r in rows[1:] if not re.match(r"^[\s:\-]+$", "".join(r))]
    return header, body, i


CAPTION_RE = re.compile(r"^\*\*(Figure|Table)\s+([A-Z0-9]+(?:\.[0-9]+)?"
                        r"(?:\s+to\s+[0-9.]+)?):\*\*\s*(.*)$")
IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def heading_plan(lines):
    """Level and printed text of every heading, for the contents page."""
    plan = []
    for line in lines:
        s = line.strip()
        if s.startswith("# ") and not s.upper().startswith("# AI-BASED"):
            title = s[2:].strip()
            if title.lower() == "title page":
                continue
            plan.append((1, title.upper()))
        elif s.startswith("## "):
            title = s[3:].strip()
            if title.lower() in ("title page", "table of contents"):
                continue
            if re.match(r"^[0-9]+\.[0-9]+\s", title):
                plan.append((2, title))
            else:
                plan.append((1, title.upper()))
    return plan


def roman(n):
    vals = ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"),
            (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"),
            (5, "v"), (4, "iv"), (1, "i"))
    out = ""
    for value, sym in vals:
        while n >= value:
            out += sym
            n -= value
    return out


# --------------------------------------------------------------------------
# renderers
# --------------------------------------------------------------------------
def render_title_page(doc, quote):
    body = [q for q in quote if q]

    def para(text, size=12, bold=False, italic=False, before=0, after=6,
             caps=False, spacing=1.15):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.first_line_indent = Inches(0)
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.line_spacing = spacing
        add_inline(p, text.upper() if caps else text, size=size,
                   base_bold=bold, base_italic=italic)
        return p

    for el in body:
        if "logo placeholder" in el:
            para(el.strip("*"), size=11, italic=True, before=24, after=20)
        elif el.startswith("**") and ("University" in el or "Department" in el):
            para(el.strip("*"), size=15, bold=True, after=4, caps=True)
        elif el.strip("*").upper() == "AI-BASED HUMAN-FOLLOWING CAR":
            para(el.strip("*"), size=20, bold=True, before=48, after=10, caps=True)
        elif el.startswith("Design, Quantized"):
            para(el, size=12, italic=True, after=20)
        elif el.startswith("A project report"):
            para(el, size=12, before=36, after=8)
        elif el.startswith("**B.Sc."):
            para(el.strip("*"), size=14, bold=True, after=26)
        elif el.startswith("**Submitted") or el.startswith("**Supervised"):
            para(el, size=12, after=4)
        elif el.startswith("Department of") or el.startswith("[University"):
            para(el, size=12, after=2)
        else:
            para(el, size=12, before=10, after=2)


def render_contents(doc, plan, page_map, body_start, total_pages):
    """Static contents entries with real page numbers and dot leaders."""
    for level, text in plan:
        if text.lower().startswith("table of contents"):
            continue
        para = doc.add_paragraph(style="TOC 1" if level == 1 else "TOC 2")
        para.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        set_run_font(para.add_run(text), size=12,
                     bold=False)
        page = page_map.get(text)
        label = ""
        if page is not None:
            label = (roman(page + 1) if page < body_start
                     else str(page - body_start + 1))
        para.add_run("\t")
        set_run_font(para.add_run(label or " "), size=12)


def render_table(doc, header, body, list_kind=None, page_map=None,
                 col_widths=None, body_start=1):
    cols = max(len(header), max((len(r) for r in body), default=0))
    table = doc.add_table(rows=1 + len(body), cols=cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = col_widths is None
    set_table_borders(table)
    cell_margins(table)

    if col_widths:
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                if idx < cols:
                    row.cells[idx].width = Cm(width)

    for c, text in enumerate(header + [""] * (cols - len(header))):
        cell = table.cell(0, c)
        cell.text = ""
        para = cell.paragraphs[0]
        para.paragraph_format.first_line_indent = Inches(0)
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_inline(para, text, size=10, base_bold=True, mono_size=9)
        set_cell_border(cell, "bottom", sz=6)
    repeat_header(table.rows[0])

    for r, row in enumerate(body, start=1):
        for c in range(cols):
            text = row[c] if c < len(row) else ""
            cell = table.cell(r, c)
            cell.text = ""
            para = cell.paragraphs[0]
            para.paragraph_format.first_line_indent = Inches(0)
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            para.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if text == "auto" and list_kind and page_map:
                key = f"{'Figure' if list_kind == 'fig' else 'Table'} {row[0].strip()}"
                page = page_map.get(key)
                if page is not None:
                    label = (roman(page + 1) if page < body_start
                             else str(page - body_start + 1))
                    set_run_font(para.add_run(label), size=10)
            else:
                add_inline(para, text, size=10, mono_size=9)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.first_line_indent = Inches(0)
    set_run_font(spacer.add_run(""), size=2)


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
def build(page_map=None, body_start=1, out=OUT):
    page_map = page_map or {}
    md = SRC.read_text(encoding="utf-8")
    lines = md.splitlines()
    doc = Document()
    build_styles(doc)
    setup_page(doc.sections[0])
    doc.core_properties.title = "AI-Based Human-Following Car"
    doc.core_properties.author = "Faysal M."

    plan = heading_plan(lines)

    i = 0
    while i < len(lines) and lines[i].strip() != "## Title Page":
        i += 1
    i += 1
    quote = []
    while i < len(lines) and (lines[i].strip().startswith(">")
                              or not lines[i].strip()):
        text = lines[i].strip()
        if text.startswith(">"):
            quote.append(text[1:].strip())
        i += 1
    render_title_page(doc, quote)

    state = {"body": False, "list_kind": None}

    while i < len(lines):
        stripped = lines[i].strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # ---- level-1 headings -----------------------------------------
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            if title.upper().startswith("1 INTRODUCTION") and not state["body"]:
                section = doc.add_section(WD_SECTION.NEW_PAGE)
                setup_page(section)
                set_numbering(section, "decimal", 1)
                footer_page_number(section)
                header_chapter(section)
                state["body"] = True
            h1 = doc.add_paragraph(title.upper(), style="Heading 1")
            h1.paragraph_format.page_break_before = True
            i += 1
            continue

        # ---- level-2 headings and front matter ------------------------
        if stripped.startswith("## "):
            title = stripped[3:].strip()
            if title.lower() == "table of contents":
                heading = doc.add_paragraph("TABLE OF CONTENTS", style="Heading 1")
                heading.paragraph_format.page_break_before = True
                render_contents(doc, plan, page_map, body_start, 0)
                i += 1
                while i < len(lines) and not lines[i].strip().startswith(("#", "|")):
                    i += 1
                continue
            if re.match(r"^[0-9]+\.[0-9]+\s", title):
                doc.add_paragraph(title, style="Heading 2")
                i += 1
                continue
            h1 = doc.add_paragraph(title.upper(), style="Heading 1")
            h1.paragraph_format.page_break_before = True
            low = title.lower()
            state["list_kind"] = ("fig" if low == "list of figures"
                                  else "tbl" if low == "list of tables"
                                  else None)
            i += 1
            continue

        if stripped.startswith("### "):
            doc.add_paragraph(stripped[4:].strip(), style="Heading 3")
            i += 1
            continue

        # ---- figures ---------------------------------------------------
        images = IMG_RE.findall(stripped)
        if images:
            if len(images) == 1:
                para = doc.add_paragraph()
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.paragraph_format.first_line_indent = Inches(0)
                para.paragraph_format.space_before = Pt(8)
                para.paragraph_format.space_after = Pt(2)
                para.paragraph_format.keep_with_next = True
                path = ROOT / images[0]
                if path.exists():
                    para.add_run().add_picture(str(path), width=Cm(14.0))
                else:
                    set_run_font(para.add_run(f"[missing figure: {images[0]}]"),
                                 size=10, italic=True)
            else:
                # a figure strip: one borderless row keeps the images level
                strip = doc.add_table(rows=1, cols=len(images))
                strip.alignment = WD_TABLE_ALIGNMENT.CENTER
                strip.autofit = False
                cell_margins(strip, left=20, right=20, top=20, bottom=20)
                width = Cm((TEXT_WIDTH_CM - 0.4) / len(images))
                for idx, img in enumerate(images):
                    cell = strip.cell(0, idx)
                    cell.width = width
                    para = cell.paragraphs[0]
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    para.paragraph_format.first_line_indent = Inches(0)
                    para.paragraph_format.space_after = Pt(0)
                    para.paragraph_format.keep_with_next = True
                    path = ROOT / img
                    if path.exists():
                        para.add_run().add_picture(str(path), width=width)
                    else:
                        set_run_font(para.add_run(f"[missing: {img}]"), size=9,
                                     italic=True)
            i += 1
            continue

        # ---- captions --------------------------------------------------
        match = CAPTION_RE.match(stripped)
        if match:
            kind, number, text = match.groups()
            para = doc.add_paragraph(style="Caption")
            set_run_font(para.add_run(f"{kind} {number}: "), size=10, bold=True)
            add_inline(para, text, size=10)
            if kind == "Table":
                para.paragraph_format.keep_with_next = True
                para.paragraph_format.space_before = Pt(10)
                para.paragraph_format.space_after = Pt(4)
            else:
                para.paragraph_format.space_before = Pt(4)
                para.paragraph_format.space_after = Pt(10)
            i += 1
            continue

        # ---- tables ----------------------------------------------------
        if is_table_start(lines, i):
            header, body, i = collect_table(lines, i)
            widths = None
            if cols_of(header) == 3 and state["list_kind"]:
                widths = [2.2, 9.4, 2.0]
            elif cols_of(header) == 2 and header[0].lower() == "abbreviation":
                widths = [4.2, 10.2]
            render_table(doc, header, body, state["list_kind"], page_map, widths,
                         body_start)
            continue

        # ---- numbered items --------------------------------------------
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            para = doc.add_paragraph()
            pf = para.paragraph_format
            pf.first_line_indent = Inches(-0.32)
            pf.left_indent = Inches(0.8)
            pf.space_after = Pt(4)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            set_run_font(para.add_run(f"{m.group(1)}. "), size=12)
            add_inline(para, m.group(2), size=12)
            i += 1
            continue

        # ---- decision notes and citations ------------------------------
        if (re.match(r"^[*\u00b9\u00b2\u00b3]", stripped)
                and stripped.endswith("*") and not stripped.startswith("**")):
            para = doc.add_paragraph()
            pf = para.paragraph_format
            pf.first_line_indent = Inches(0)
            pf.space_before = Pt(8)
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            note = re.sub(r"^([*\u00b9\u00b2\u00b3]*)\s*\*?", r"\1 ", stripped)
            note = re.sub(r"\*+\s*$", "", note).strip()
            set_run_font(para.add_run(note), size=9, italic=True)
            i += 1
            continue

        # ---- ordinary paragraph ----------------------------------------
        add_inline(doc.add_paragraph(), stripped, size=12)
        i += 1

    # drop trailing empty paragraphs so the report ends on its last page
    while True:
        paragraphs = doc.paragraphs
        if not paragraphs:
            break
        last = paragraphs[-1]
        has_drawing = last._p.findall(".//" + qn("w:drawing"))
        if last.text.strip() or has_drawing:
            break
        last._p.getparent().remove(last._p)

    first = doc.sections[0]
    set_numbering(first, "lowerRoman", 1)
    footer_page_number(first)
    first.header.is_linked_to_previous = False
    first.header.paragraphs[0].text = ""

    doc.save(out)
    return out, plan


def cols_of(header):
    return len(header)


# --------------------------------------------------------------------------
# measure and settle
# --------------------------------------------------------------------------
def to_pdf(docx_path):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf",
                    "--outdir", str(Path("/tmp")), str(docx_path)],
                   check=True, capture_output=True)
    return Path("/tmp") / (Path(docx_path).stem + ".pdf")


def page_texts(pdf):
    out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                         check=True, capture_output=True, text=True).stdout
    return out.split("\f")


def is_contents_page(text):
    """True for a contents page: several dot leaders ending in a page number."""
    return len(re.findall(r"\.{3,}\s*[0-9ivxlIVXL]+\s*$", text, re.M)) >= 3


def measure(pdf, plan):
    pages = page_texts(pdf)
    body_start = None
    for idx, text in enumerate(pages):
        if "1 INTRODUCTION" in text and not is_contents_page(text):
            body_start = idx
            break
    if body_start is None:
        body_start = 1
    def find(targets, start):
        found = {}
        cursor = start
        for target in targets:
            for idx in range(cursor, len(pages)):
                if is_contents_page(pages[idx]):
                    continue
                if target in pages[idx]:
                    found[target] = idx
                    cursor = idx
                    break
        return found

    headings = [t for _, t in plan if not t.lower().startswith("table of contents")]
    page_map = find(headings, 0)

    # captions are measured from the start of the body, in document order,
    # so the lists of figures and tables carry true page numbers
    pairs = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        m = CAPTION_RE.match(line.strip())
        if not m:
            continue
        kind, number = m.group(1), m.group(2)
        nums = re.findall(r"[A-Z0-9]+\.[0-9]+", number)
        bounds = re.match(r"^([A-Z0-9]+)\.([0-9]+)\s+to\s+[A-Z0-9]+\.([0-9]+)$", number)
        if bounds and len(nums) == 2:
            prefix, first, last = bounds.group(1), int(bounds.group(2)), int(bounds.group(3))
            nums = [f"{prefix}.{n}" for n in range(first, last + 1)]
        pairs.append(([f"{kind} {n}" for n in nums], f"{kind} {number}:"))

    cursor = body_start
    for keys, needle in pairs:
        found = find([needle], cursor)
        if needle in found:
            for key in keys:
                page_map[key] = found[needle]
            cursor = found[needle]
    return page_map, body_start, len(pages)


def settle(rounds=4):
    page_map, body_start, total = None, 1, 0
    docx_path = OUT
    for n in range(rounds):
        docx_path, plan = build(page_map, body_start)
        pdf = to_pdf(docx_path)
        new_map, new_start, total = measure(pdf, plan)
        if new_map == page_map and new_start == body_start:
            print(f"settled after {n + 1} passes: {total} pages")
            break
        page_map, body_start = new_map, new_start
    else:
        docx_path, plan = build(page_map, body_start)
        pdf = to_pdf(docx_path)
        print(f"final pass: {total} pages")
    return docx_path, pdf, total


if __name__ == "__main__":
    path, pdf, total = settle()
    print(f"written: {path}\npdf: {pdf} ({total} pages)")
