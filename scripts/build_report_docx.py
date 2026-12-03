#!/usr/bin/env python3
"""Build UGV_Technical_Report.docx — AI-Based Human-Following Car (A4, IEEE-style)
from UGV_Technical_Report.md. Follows the anthropics/skills@docx
gotchas: real page-A4 sizing, DXA table widths, shaded headers (CLEAR shading),
real bullet styles (no literal '•'), ToC built on HeadingLevel heading styles,
no literal newlines inside runs."""

import re
import sys
from pathlib import Path

import docx
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER, WD_LINE_SPACING, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips

MD_PATH = Path("UGV_Technical_Report.md")
DOCX_PATH = Path("UGV_Technical_Report.docx")

NAVY = RGBColor(0x00, 0x00, 0x00)      # heading accent (monochrome)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT_ROW = "F2F2F2"                    # zebra fill (gray)
HEADER_FILL = "000000"                  # table header fill (black)
CODE_FILL = "F6F6F6"
QUOTE_FILL = "F1F1F1"

CONTENT_TWIPS = 9298                    # A4 width minus 2.3 cm margins
BODY_FONT = "Times New Roman"
HEAD_FONT = "Times New Roman"
MONO_FONT = "Times New Roman"   # single family per report spec

# The cover text has exactly one owner: the markdown title block (everything
# before "## Abstract"). It used to be duplicated here as constants, which let
# the .md title and the built cover drift apart. parse_cover() reads it back.
def parse_cover(lines, abstract_idx):
    """Return (title, subtitle, author, meta_lines) from the markdown title block."""
    title = subtitle = author = None
    meta = []
    for raw in lines[:abstract_idx]:
        s = raw.strip()
        if not s or set(s) <= {"-"}:
            continue
        if title is None and s.startswith("# "):
            title = s[2:].strip()
        elif subtitle is None and s.startswith("## "):
            subtitle = s[3:].strip()
        elif author is None and s.startswith("**") and s.endswith("**"):
            author = s.strip("*").strip()
        else:
            meta.append(s.strip("*").strip())
    return title, subtitle, author, meta


# ---------------------------------------------------------------- helpers
def set_a4(section):
    section.page_width = Twips(11906)   # 21.0 cm
    section.page_height = Twips(16838)  # 29.7 cm
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)


def add_page_number_footer(section):
    footer = section.footer
    # left: running title; right: Page X of Y
    table = footer.add_table(1, 2, width=Cm(16.4))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    insert_ordered(tblPr, borders, "tblBorders", TBLPR_ORDER)
    left, right = table.rows[0].cells
    p = left.paragraphs[0]
    p.text = "AI-Based Human-Following Car"
    p.style = footer.paragraphs[0].style
    for run in p.runs:
        run.font.name = HEAD_FONT
        run.font.size = Pt(8)
        run.font.color.rgb = GRAY
    # kill the footer's default empty paragraph
    first = footer.paragraphs[0]
    first._element.getparent().remove(first._element)
    p2 = right.paragraphs[0]
    p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    def field(instr):
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), instr)
        run = docx.oxml.shared.OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        fonts = OxmlElement("w:rFonts")
        fonts.set(qn("w:ascii"), HEAD_FONT)
        rpr.append(fonts)
        sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "16"); rpr.append(sz)
        run.append(rpr)
        txt = OxmlElement("w:t"); txt.text = "1"
        run.append(txt)
        fld.append(run)
        p2._p.append(fld)

    field("PAGE")
    sep = p2.add_run("  of  ")
    for r in (sep,):
        r.font.name = HEAD_FONT; r.font.size = Pt(8); r.font.color.rgb = GRAY
    field("NUMPAGES")
    # bottom border on the footer table's paragraph? keep plain.


def style_setup(doc):
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(13)
    normal.paragraph_format.space_after = Pt(1.5)
    normal.paragraph_format.line_spacing = 1.0
    normal.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    def heading(name, size, color, before, after, italic=False, caps=False):
        s = st[name]
        s.font.name = HEAD_FONT
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.italic = italic
        s.font.color.rgb = color
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    heading("Heading 1", 17, NAVY, 6, 3)
    heading("Heading 2", 15, NAVY, 5, 2)
    heading("Heading 3", 13.5, RGBColor(0x1A, 0x1A, 0x1A), 4, 2)
    heading("Heading 4", 13, RGBColor(0x1A, 0x1A, 0x1A), 8, 3, italic=True)

    for lname in ("List Bullet", "List Bullet 2", "List Number"):
        s = st[lname]
        s.font.name = BODY_FONT
        s.font.size = Pt(13)
        s.paragraph_format.space_after = Pt(3)

    cap = st.add_style("CaptionC", WD_STYLE_TYPE.PARAGRAPH)
    cap.font.name = HEAD_FONT
    cap.font.size = Pt(10)
    cap.font.italic = True
    cap.font.color.rgb = GRAY
    cap.paragraph_format.space_after = Pt(6)


PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr",
             "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd",
             "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN",
             "bidi", "adjustRightInd", "snapToGrid", "spacing", "ind",
             "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc",
             "textDirection", "textAlignment", "textboxTightWrap",
             "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]
TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual",
               "tblStyleRowBandSize", "tblStyleColBandSize", "tblW", "jc",
               "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout",
               "tblCellMar", "tblLook", "tblCaption", "tblDescription"]
TCPR_ORDER = ["cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders",
              "shd", "noWrap", "tcMar", "textDirection", "tcFitText",
              "vAlign", "hideMark"]


def insert_ordered(parent, el, tag, order):
    """Insert el into parent at its schema position for parent's tag order."""
    want = order.index(tag)
    for child in parent:
        name = docx.oxml.ns.nsmap and child.tag
        tagname = child.tag.split("}")[-1]
        if tagname in order and order.index(tagname) > want:
            child.addprevious(el)
            return
        if tagname not in order:      # unknown late element (e.g. exAnswer)
            continue
    parent.append(el)


def add_bottom_border(paragraph, color="808080", sz="6"):
    pPr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), sz)
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    insert_ordered(pPr, pbdr, "pBdr", PPR_ORDER)


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    insert_ordered(tcPr, shd, "shd", TCPR_ORDER)


def cell_margins(table, left=80, right=80, top=40, bottom=40):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for name, val in (("top", top), ("left", left),
                      ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    insert_ordered(tblPr, mar, "tblCellMar", TBLPR_ORDER)


# ------------------------------------------------------------- inline text
MATH_MAP = [
    (r"\\geq?", " ≥ "), (r"\\leq?", " ≤ "), (r"\\ll", " ≪ "),
    (r"\\iff\\b", " ⇔ "), (r"\\qquad", " "), (r"\\quad", " "), (r"\\deg", "°"), (r"\\circ", "°"),
    (r"\\times", "×"), (r"\\cdot", "·"), (r"\\pm", "±"),
    (r"\\approx", "≈"), (r"\\wedge", " ∧ "), (r"\\vee", " ∨ "),
    (r"\\forall", "∀"), (r"\\exists", "∃"), (r"\\in", "∈"),
    (r"\\Rightarrow", " ⇒ "), (r"\\mapsto", " ↦ "), (r"\\to", " → "),
    (r"\\Delta", "Δ"), (r"\\delta", "δ"), (r"\\alpha", "α"), (r"\\theta", "θ"),
    (r"\\tau", "τ"), (r"\\omega", "ω"), (r"\\epsilon", "ε"), (r"\\sigma", "σ"),
    (r"\\mu", "μ"), (r"\\gamma", "γ"), (r"\\lambda", "λ"), (r"\\pi", "π"),
    (r"\\ell", "ℓ"),
    (r"\\max\\b", "max"), (r"\\min\\b", "min"), (r"\\log\\b", "log"),
    (r"\\exp\\b", "exp"), (r"\\sqrt", "√"), (r"\\infty", "∞"),
    (r"\\sum\\b", "Σ "),

    (r"\\\\top\b", "ᵀ"), (r"\^\{-1\}", "⁻¹"),
    (r"\\left|\\right|\\bigl?|\\Bigl?|\\biggl?|\\Biggl?", ""),
    (r"\\,", " "), (r"\\;", " "), (r"\\!", ""), (r"\\ ", " "),
    (r"\\{", "{"), (r"\\}", "}"),
]


def latex_to_unicode(text):
    """Best-effort LaTeX → readable unicode for Word rendering."""
    out = text
    # \underbrace{X}_{label} → X
    out = re.sub(r"\\underbrace\{(.*?)\}_\{[^{}]*\}", r"\1", out, flags=re.S)
    # \frac / \tfrac {a}{b} → a/b (single level)
    for _ in range(3):
        out = re.sub(r"\\[t]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", out)
    # \bar{X} → X̄
    out = re.sub(r"\\bar\{([^{}]*)\}", "\\1\u0304", out)
    out = re.sub(r"\\hat\{([^{}]*)\}", "\\1\u0302", out)
    out = re.sub(r"\\tilde\{([^{}]*)\}", "\\1\u0303", out)
    out = re.sub(r"\\(?:mathrm|text|operatorname)\{([^{}]*)\}", r"\1", out)
    for _ in range(3):
        out = re.sub(r"\\(?:mathrm|text|operatorname)\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", r"\1", out)
    out = re.sub(r"\\(?:mathrm|text|operatorname)\b", "", out)
    for pat, rep in MATH_MAP:
        out = re.sub(pat, rep, out)
    out = out.replace("$", "")
    return re.sub(r"\s+", " ", out).strip()


INLINE_RE = re.compile(
    r"(\$\$)\|(.)"   # placeholder, unused
)


def add_inline(par, text, base_italic=False, base_size=None, base_color=None,
               math_italic=True):
    """Tokenize markdown inline formatting into runs."""
    tokens = re.split(r"(\*\*.+?\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$|\[[^\]]+\]\([^)]+\))",
                      text)
    for tok in tokens:
        if not tok:
            continue
        italic, bold, code, is_math = base_italic, False, False, False
        content = tok
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            italic, content = True, tok[2:-2]  # run-in heads set in italic, never bold
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            italic, content = True, tok[1:-1]
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            code, content = True, tok[1:-1]
        elif tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            is_math, content = True, tok[1:-1]
        elif re.match(r"^\[[^\]]+\]\([^)]+\)$", tok):
            m = re.match(r"^\[([^\]]+)\]\([^)]+\)$", tok)
            content = m.group(1)
        run = par.add_run(content)
        run.italic = italic or (math_italic and is_math)
        run.bold = bold
        if code or (is_math and not text.startswith("$")):
            run.font.name = MONO_FONT if code else None
        if code:
            run.font.size = Pt((base_size or 10.5) - 0.5)
        run.font.name = (MONO_FONT if code else run.font.name)  # keep family
        if base_size:
            run.font.size = Pt(base_size)
        if base_color:
            run.font.color.rgb = base_color
        if is_math and math_italic and not code:
            run.font.name = BODY_FONT
            run.text = latex_to_unicode(content) if not content.isupper() else content
    return par


# ------------------------------------------------------------- block parser
def split_row(line):
    line = line.strip()
    line = re.sub(r"^\|", "", line)
    line = re.sub(r"\|$", "", line)
    return [c.strip() for c in line.split("|")]


def is_table_sep(row_cells):
    return bool(row_cells) and all(
        re.fullmatch(r":?-{2,}:?", c) for c in row_cells if c)


def booktabs(table):
    """Academic table rules: outer top/bottom rules, one rule under the header, no verticals."""
    tblPr = table._tbl.tblPr
    for old in tblPr.findall(qn("w:tblBorders")):
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, val, sz in (("top", "single", "12"), ("left", "none", None),
                          ("bottom", "single", "12"), ("right", "none", None),
                          ("insideH", "none", None), ("insideV", "none", None)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "000000")
        borders.append(el)
    insert_ordered(tblPr, borders, "tblBorders", TBLPR_ORDER)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        for old in tcPr.findall(qn("w:tcBorders")):
            tcPr.remove(old)
        tcB = OxmlElement("w:tcBorders")
        b = OxmlElement("w:bottom")
        b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "6")
        b.set(qn("w:space"), "0"); b.set(qn("w:color"), "000000")
        tcB.append(b)
        insert_ordered(tcPr, tcB, "tcBorders", TCPR_ORDER)


def add_table(doc, header, rows):
    ncols = len(header)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    # widths follow how much text each column actually carries, so long-text
    # columns get the space they need instead of wrapping into tall rows
    avg = []
    for i, h in enumerate(header):
        lens = [len(r[i]) for r in rows if i < len(r)]
        avg.append(max(len(h), (sum(lens) / len(lens)) if lens else len(h), 1))
    weights = [a ** 0.75 for a in avg]
    total_w = sum(weights)
    widths = [int(CONTENT_TWIPS * w / total_w) for w in weights]
    widths[-1] += CONTENT_TWIPS - sum(widths)
    table.allow_autofit = False
    for i, cell in enumerate(table.rows[0].cells):
        cell.width = Twips(widths[i])
        # no fill: white table body, for black-and-white printing
        shade_cell(cell, "FFFFFF")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        add_inline(p, header[i], base_size=10.0)
        for run in p.runs:
            run.font.color.rgb = NAVY
            run.font.name = HEAD_FONT
    for r, row_data in enumerate(rows):
        row = table.rows[r + 1]
        for i, cell in enumerate(row.cells):
            cell.width = Twips(widths[min(i, len(widths) - 1)])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            text = row_data[i] if i < len(row_data) else ""
            add_inline(p, text, base_size=9.5)
            for run in p.runs:
                run.font.size = Pt(9.5)
                run.font.name = run.font.name or BODY_FONT
            shade_cell(cell, "FFFFFF")
    trPr = table.rows[0]._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    trPr.append(tblHeader)
    cell_margins(table, 30, 30, 10, 10)
    booktabs(table)
    # spacing paragraph after the table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(1)
    sp.paragraph_format.space_before = Pt(0)
    for run in sp.runs:
        run.font.size = Pt(4)
    return table


def add_code_block(doc, lines):
    for line in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.4)
        run = p.add_run(line if line else " ")
        run.font.name = MONO_FONT
        run.font.size = Pt(8.0)
        shade_para(p, CODE_FILL)
    # closing spacing
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    for run in p.runs:
        run.font.size = Pt(4)


def shade_para(par, fill):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    insert_ordered(pPr, shd, "shd", PPR_ORDER)


def add_math_block(doc, latex):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(latex_to_unicode(latex))
    run.italic = True
    run.font.name = BODY_FONT
    run.font.size = Pt(13)
    shade_para(p, QUOTE_FILL)


FIG_NO = 0


def add_image(doc, alt, path, standalone=True):
    """Embed one figure. Alt text may carry a width in cm: "caption|15.6"."""
    global FIG_NO
    width_cm = 7.0
    if "|" in alt:
        alt, _w = alt.rsplit("|", 1)
        try:
            width_cm = float(_w)
        except ValueError:
            alt = f"{alt}|{_w}"
    alt = alt.strip()
    img = Path(path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    if img.exists():
        full = str((Path.cwd() / path).resolve())
        run = p.add_run()
        try:
            from PIL import Image as _PILImage
            _iw, _ih = _PILImage.open(full).size
        except Exception:
            _iw, _ih = 1, 1
        if standalone and _ih / max(_iw, 1) > 1.6:
            # portrait diagram: cap the height so it cannot claim a whole page
            run.add_picture(full, height=Cm(8.6))
        else:
            run.add_picture(full, width=Cm(width_cm if standalone else 5.0))
    else:
        r = p.add_run(f"[missing image: {path}]")
        r.font.color.rgb = RGBColor(0xA0, 0x30, 0x30)
    FIG_NO += 1
    cap = doc.add_paragraph(f"Fig. {FIG_NO}. {alt}")
    cap.style = doc.styles["CaptionC"]
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_image_row(doc, items, gap_cm=0.25):
    """Several images side by side in one paragraph (n-up figure strip)."""
    global FIG_NO
    n = len(items)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    content_cm = CONTENT_TWIPS / 1440.0 * 2.54
    w = ((content_cm - gap_cm * (n - 1)) / n) * 0.85
    for k, (_alt, path) in enumerate(items):
        if Path(path).exists():
            p.add_run().add_picture(str((Path.cwd() / path).resolve()), width=Cm(w))
            if k < n - 1:
                p.add_run(" ")
        else:
            r = p.add_run(f"[missing image: {path}]")
            r.font.color.rgb = RGBColor(0xA0, 0x30, 0x30)
    FIG_NO += n


def add_toc_field(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    r1 = p.add_run()
    fld = OxmlElement("w:fldChar"); fld.set(qn("w:fldCharType"), "begin")
    r1._r.append(fld)
    r2 = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = r' TOC \o "1-3" \h \z \u '
    r2._r.append(instr)
    r3 = p.add_run()
    fsep = OxmlElement("w:fldChar"); fsep.set(qn("w:fldCharType"), "separate")
    r3._r.append(fsep)
    r4 = p.add_run("Table of contents — open this document in Microsoft Word and "
                   "press F9 (or right-click → Update Field) to populate headings "
                   "and page numbers.")
    r4.italic = True
    r4.font.color.rgb = GRAY
    r5 = p.add_run()
    fend = OxmlElement("w:fldChar"); fend.set(qn("w:fldCharType"), "end")
    r5._r.append(fend)


def add_frontpage(doc, title, subtitle, author, meta):
    """Title page: centred title block, attribution, rule; unnumbered."""
    for _ in range(9):
        sp = doc.add_paragraph()
        sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        sp.paragraph_format.space_after = Pt(0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(title)
    r.font.name = HEAD_FONT
    r.font.size = Pt(24)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.left_indent = Cm(1.6)
    p.paragraph_format.right_indent = Cm(1.6)
    r = p.add_run(subtitle)
    r.font.name = HEAD_FONT
    r.font.size = Pt(13.5)
    r.font.italic = True
    r.font.color.rgb = GRAY

    rule = doc.add_paragraph()
    rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_bottom_border(rule, color="2E4A6B", sz="8")
    rule.paragraph_format.space_before = Pt(0)
    rule.paragraph_format.space_after = Pt(18)

    if author:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        r = p.add_run(author)
        r.font.name = HEAD_FONT
        r.font.size = Pt(13)

    for line in [ln for ln in meta.split("\n") if ln.strip()]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.left_indent = Cm(2.2)
        p.paragraph_format.right_indent = Cm(2.2)
        r = p.add_run(line.strip())
        r.font.name = HEAD_FONT
        r.font.size = Pt(10)
        r.font.color.rgb = GRAY



# ------------------------------------------------------------------- main
def main():
    raw_lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    abstract_idx = next(idx for idx, ln in enumerate(raw_lines)
                        if ln.strip() == "## Abstract")
    # the cover text is read from the title block, then that block is dropped
    DOC_TITLE, DOC_SUBTITLE, DOC_AUTHOR, DOC_META = parse_cover(raw_lines, abstract_idx)
    DOC_META = "\n".join(DOC_META)
    lines = raw_lines[abstract_idx:]
    # content-wide de-branding: the platform is referred to as the UGV
    lines = [re.sub("\\bULTRON\\b", "UGV", ln) for ln in lines]

    doc = Document()
    _cp = doc.core_properties
    _cp.title = DOC_TITLE
    _cp.subject = DOC_SUBTITLE
    _cp.author = DOC_AUTHOR
    _cp.category = "IEEE-style technical report"
    _cp.comments = "AI-based human-following car: technical report"
    set_a4(doc.sections[0])
    style_setup(doc)
    add_page_number_footer(doc.sections[0])
    _sec = doc.sections[0]
    _sec.different_first_page_header_footer = True
    _hp = _sec.header.paragraphs[0]
    _hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _hp.paragraph_format.space_after = Pt(4)
    _hr = _hp.add_run("AI-Based Human-Following Car  ·  Faysal M.  ·  2026")
    _hr.font.name = HEAD_FONT
    _hr.font.size = Pt(8.5)
    _hr.font.color.rgb = GRAY
    add_bottom_border(_hp, color="B8C0CA", sz="6")
    _fp = _sec.first_page_footer
    _fp.is_linked_to_previous = False
    for _extra in list(_fp.paragraphs)[1:]:
        _extra._element.getparent().remove(_extra._element)

    # ---- front page
    add_frontpage(doc, DOC_TITLE, DOC_SUBTITLE, DOC_AUTHOR, DOC_META)

    # ---- parse body
    i = 0
    n = len(lines)
    skip_toc_list = False
    in_refs = False
    toc_pages = {}
    _tp = Path("toc_pages.json")
    if _tp.exists():
        import json as _json
        toc_pages = _json.loads(_tp.read_text(encoding="utf-8"))
    pending = []          # buffered paragraphs before adding (unused yet)
    code_buf, code_lang = [], None
    in_code = False
    table_buf = []
    in_table = False

    def flush_table():
        nonlocal table_buf, in_table
        if len(table_buf) >= 2:
            header = split_row(table_buf[0])
            rows = []
            for ln in table_buf[1:]:
                cells = split_row(ln)
                if is_table_sep(cells):
                    continue
                rows.append(cells)
            if rows and header:
                add_table(doc, header, rows)
        table_buf, in_table = [], False

    def flush_code():
        nonlocal code_buf, code_lang, in_code
        if code_buf:
            add_code_block(doc, code_buf)
        code_buf, code_lang, in_code = [], None, False

    while i < n:
        raw = lines[i]
        line = raw.rstrip()

        # fenced code
        if in_code:
            if line.strip().startswith("```"):
                flush_code()
            else:
                code_buf.append(line)
            i += 1
            continue
        if line.strip().startswith("```"):
            flush_table()
            in_code = True
            code_lang = line.strip()[3:]
            code_buf = []
            i += 1
            continue

        # table lines
        if line.startswith("|") or (in_table and line.startswith("|")):
            if not in_table and table_buf:
                pass
            in_table = True
            table_buf.append(line)
            i += 1
            continue
        elif in_table:
            flush_table()

        # blank
        if not line.strip():
            i += 1
            continue

        # horizontal rule
        if re.fullmatch(r"-{3,}", line.strip()):
            hr = doc.add_paragraph()
            add_bottom_border(hr)
            i += 1
            continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
            if text == "Table of Contents":
                h = doc.add_heading("Table of Contents", level=2)
                h.paragraph_format.page_break_before = True
                skip_toc_list = True
                i += 1
                continue
            if skip_toc_list and not text.startswith(("1.", "2.", "3.", "4.", "5.",
                                                      "-", "**", "10.", "9.")):
                # first heading after the manual ToC ends the skip
                skip_toc_list = False
            if skip_toc_list:
                i += 1
                continue
            h = doc.add_heading(text, level=level)
            if level == 1:
                h.paragraph_format.page_break_before = True
                h.paragraph_format.space_after = Pt(6)
                add_bottom_border(h, color="2E4A6B", sz="8")
            if level == 2 and text == "Abstract":
                h.paragraph_format.page_break_before = True
            if level == 1 and text.strip() == "References":
                in_refs = True
            i += 1
            continue

        # n-up image strip: two or more images on one line
        _imgs = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
        if len(_imgs) > 1 and line.strip().startswith("!["):
            add_image_row(doc, _imgs)
            i += 1
            continue

        # standalone image
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", line.strip())
        if m:
            add_image(doc, m.group(1), m.group(2))
            i += 1
            continue

        # list item (bullet / numbered), possibly containing an image
        m = re.match(r"^(\s*)[-•]\s+(.*)$", line)
        if m:
            body = m.group(2)
            img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)(.*)$", body)
            if img_m:
                add_image(doc, img_m.group(1), img_m.group(2), standalone=False)
                rest = img_m.group(3).strip()
                if rest:
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Cm(0.75)
                    add_inline(p, rest)
            else:
                p = doc.add_paragraph(style="List Bullet")
                p.paragraph_format.space_after = Pt(3)
                add_inline(p, body)
            i += 1
            continue
        m = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
        if m:
            if skip_toc_list and " \u00b7 " in line:
                for item in line.split(" \u00b7 "):
                    t = item.strip()
                    if not t:
                        continue
                    tp = doc.add_paragraph()
                    tp.paragraph_format.left_indent = Cm(1.0)
                    tp.paragraph_format.first_line_indent = Cm(-1.0)
                    tp.paragraph_format.space_after = Pt(2.5)
                    tp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    plain = t.replace("**", "").strip()
                    mm = re.match(r"^(\d+)\.", plain)
                    if mm:
                        key = mm.group(1)
                    elif plain.startswith("Appendices"):
                        key = "Appendix A"
                    elif plain.startswith("References"):
                        key = "References"
                    else:
                        key = plain.split("(")[0].strip()
                    add_inline(tp, t, base_size=12)
                    if key in toc_pages:
                        tp.paragraph_format.tab_stops.add_tab_stop(
                            Cm(16.9), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
                        rn = tp.add_run("\t" + str(toc_pages[key]))
                        rn.font.name = HEAD_FONT
                        rn.font.size = Pt(12)
                skip_toc_list = False
                i += 1
                continue
            p = doc.add_paragraph()
            if in_refs:
                p.paragraph_format.left_indent = Cm(0.85)
                p.paragraph_format.first_line_indent = Cm(-0.85)
                p.paragraph_format.space_after = Pt(2.5)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                add_inline(p, f"{m.group(2)}.  {m.group(3)}", base_size=12)
                i += 1
                continue
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            add_inline(p, f"{m.group(2)}.  {m.group(3)}")
            i += 1
            continue

        # block math $$...$$
        if line.strip().startswith("$$"):
            buf = [line.strip()[2:]]
            i += 1
            while i < n and not lines[i].strip().endswith("$$"):
                buf.append(lines[i])
                i += 1
            if i < n:
                tail = lines[i].strip()
                buf.append(tail[:-2] if tail.endswith("$$") else tail)
                i += 1
            latex = "\n".join(buf).strip()
            add_math_block(doc, latex)
            continue

        # caption-ish lines
        stripped = line.strip()
        if re.match(r"^\*(Fig\..*|.*End of report.*|.*≈\d+ words.*)$", stripped) \
                or (stripped.startswith("*") and stripped.endswith("*")
                    and len(stripped) > 2 and "**" not in stripped
                    and len(stripped) < 400):
            content = stripped[1:-1].strip()
            p = doc.add_paragraph(style="CaptionC")
            add_inline(p, content, base_italic=True, base_size=9,
                       base_color=GRAY)
            i += 1
            continue

        # plain paragraph (may contain inline image)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*(.*)$", stripped)
        if img_m and img_m.group(3):
            add_image(doc, img_m.group(1), img_m.group(2), standalone=False)
            rest = img_m.group(3).strip()
            if rest:
                p = doc.add_paragraph(style="CaptionC")
                add_inline(p, rest)
            i += 1
            continue

        p = doc.add_paragraph()
        if stripped.count("`") >= 8:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if stripped.startswith(("**Figures.**", "**Tables.**", "**Abbreviations.**",
                                "**Keywords.**")):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(6)
            add_inline(p, stripped, base_size=11.5)
        else:
            add_inline(p, stripped)
        i += 1

    flush_table()
    flush_code()

    doc.save(DOCX_PATH)

    # post-save fix: python-docx stock template emits <w:zoom w:val="bestFit"/>
    # without the schema-required percent attribute — patch it in place.
    import shutil, zipfile as _zf
    _tmp = str(DOCX_PATH) + ".patched"
    with _zf.ZipFile(DOCX_PATH) as _in, \
            _zf.ZipFile(_tmp, "w", _zf.ZIP_DEFLATED) as _out:
        for _item in _in.infolist():
            _data = _in.read(_item.filename)
            if _item.filename == "word/settings.xml":
                _txt = _data.decode("utf-8")
                _txt = re.sub(r"<w:zoom(?:\s+[^>]*?)?/>",
                              "<w:zoom w:percent=\"100\"/>", _txt, count=1)
                _data = _txt.encode("utf-8")
            _out.writestr(_item, _data)
    shutil.move(_tmp, DOCX_PATH)

    print(f"wrote {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")

    # single-family mandate: the font pass is a post-save step of the one build
    # command, not a separate thing an operator must remember to run.
    import normalize_fonts
    normalize_fonts.main()


if __name__ == "__main__":
    sys.exit(main())
