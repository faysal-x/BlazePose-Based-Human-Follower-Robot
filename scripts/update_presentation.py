"""Add data slides to UGV_Presentation.pptx, in the deck's own visual language.

Four slides are inserted: wiring and power, code footprint, measured results,
and a plain statement of scope. Existing slides keep their content; only the
page numerals are rewritten so the deck stays sequential.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

DECK = Path("UGV_Presentation.pptx")

INK = RGBColor(0x0F, 0x17, 0x2A)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTE = RGBColor(0x64, 0x74, 0x8B)
PAPER = RGBColor(0xF8, 0xFA, 0xFC)
RULE = RGBColor(0xD5, 0xDC, 0xE6)
BLUE = RGBColor(0x02, 0x84, 0xC7)
BLUE_D = RGBColor(0x03, 0x69, 0xA1)
AMBER = RGBColor(0xD9, 0x77, 0x06)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SANS = "Calibri"
MONO = "Consolas"

W, H = Inches(13.333), Inches(7.5)


# ----------------------------------------------------------------- helpers
def text(slide, x, y, w, h, body, size=12, bold=False, color=INK,
         font=SANS, align=PP_ALIGN.LEFT, italic=False, spacing=1.0,
         anchor=MSO_ANCHOR.TOP, space_after=0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = body if isinstance(body, list) else [body]
    for k, line in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return box


def rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75,
         shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(line_w)
    s.text_frame.word_wrap = True
    return s


def slide_chrome(slide, kicker, title, number):
    """Kicker, title, accent rule and page numeral, as on the built slides."""
    rect(slide, 0, 0, 0.10, 7.5, fill=BLUE)
    text(slide, 0.55, 0.30, 7.0, 0.26, kicker, size=10.5, bold=True,
         color=BLUE, spacing=0.9)
    text(slide, 0.55, 0.60, 11.2, 0.62, title, size=26, bold=True, color=INK)
    rect(slide, 0.58, 1.33, 1.35, 0.045, fill=BLUE)
    text(slide, 11.9, 0.32, 0.9, 0.3, number, size=11, bold=True, color=MUTE,
         align=PP_ALIGN.RIGHT, font=MONO)
    return


def footer(slide, left, right="UGV v1.0  |  2026"):
    rect(slide, 0.55, 7.02, 12.23, 0.012, fill=RULE)
    text(slide, 0.55, 7.12, 8.75, 0.24, left, size=9.5, color=MUTE)
    text(slide, 9.40, 7.12, 3.38, 0.24, right, size=9.5, color=MUTE,
         align=PP_ALIGN.RIGHT)


def new_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def insert_at(prs, slide, index):
    ids = prs.slides._sldIdLst
    entries = list(ids)
    target = entries[-1]
    ids.remove(target)
    ids.insert(index, target)


# ------------------------------------------------------- 1. wiring and power
def slide_hardware(prs, number):
    s = new_slide(prs)
    slide_chrome(s, "HARDWARE", "Wiring and Power: 12 Volts, Two Bridges", number)

    s.shapes.add_picture("fig_wiring.png", Inches(0.55), Inches(1.72),
                         width=Inches(5.60))
    text(s, 0.55, 6.36, 5.60, 0.3,
         "Control in black, power in the lower panel. Six lines per side.",
         size=9.5, color=MUTE, italic=True)

    # right column: three facts
    facts = [("2", "L298N dual H-bridges,\none per side"),
             ("4", "geared motors, front and rear\nin parallel per channel"),
             ("5 V", "regulated for the ESP32 by an\nLM2596 from the same 12 V pack")]
    y = 1.72
    for big, cap in facts:
        rect(s, 7.05, y, 5.73, 0.82, fill=PAPER)
        rect(s, 7.05, y, 0.055, 0.82, fill=BLUE)
        text(s, 7.22, y + 0.13, 1.05, 0.55, big, size=24, bold=True,
             color=BLUE_D, font=MONO)
        text(s, 8.32, y + 0.11, 4.32, 0.6, cap.split("\n"), size=10,
             color=SLATE, spacing=0.95)
        y += 0.92

    # pin table
    text(s, 7.05, 4.52, 5.73, 0.26, "ESP32 GPIO  →  L298N terminal", size=10,
         bold=True, color=INK)
    rows = [("33 / 32", "ENA / ENB", "left"),
            ("25, 26", "IN1, IN2", "left"),
            ("27, 14", "IN3, IN4", "left"),
            ("22 / 5", "ENA / ENB", "right"),
            ("23, 21", "IN1, IN2", "right"),
            ("19, 18", "IN3, IN4", "right")]
    top = 4.82
    tbl = s.shapes.add_table(len(rows) + 1, 3, Inches(7.05), Inches(top),
                             Inches(5.73), Inches(0.25 * (len(rows) + 1)))
    table = tbl.table
    for row in table.rows:
        row.height = Inches(0.25)
    table.columns[0].width = Inches(1.85)
    table.columns[1].width = Inches(2.10)
    table.columns[2].width = Inches(1.78)
    head = ("GPIO", "terminal", "side")
    for c, htxt in enumerate(head):
        cell = table.cell(0, c)
        cell.text = htxt
        cell.fill.solid(); cell.fill.fore_color.rgb = INK
        par = cell.text_frame.paragraphs[0]
        par.font.name = SANS; par.font.size = Pt(9.5); par.font.bold = True
        par.font.color.rgb = WHITE
    for r, (gpio, term, side) in enumerate(rows, start=1):
        for c, val in enumerate((gpio, term, side)):
            cell = table.cell(r, c)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r % 2 else PAPER
            par = cell.text_frame.paragraphs[0]
            par.font.name = MONO if c == 0 else SANS
            par.font.size = Pt(9.5)
            par.font.color.rgb = INK if c == 0 else SLATE
    text(s, 7.05, 6.62, 5.73, 0.3,
         "Grounds common to pack, drivers, converter and board.",
         size=9.5, color=MUTE, italic=True)

    footer(s, "2 × L298N  ·  4 geared motors  ·  12 V pack, 5 V logic")
    return s


# ---------------------------------------------------------- 2. code footprint
def slide_code(prs, number):
    s = new_slide(prs)
    slide_chrome(s, "CODE FOOTPRINT", "How Much Code Runs the Car", number)

    rect(s, 0.55, 1.70, 2.95, 3.05, fill=INK)
    text(s, 0.80, 1.92, 2.5, 0.9, "5,318", size=46, bold=True, color=WHITE,
         font=MONO)
    text(s, 0.82, 2.78, 2.5, 0.3, "LINES OF CODE", size=10.5, bold=True,
         color=BLUE, font=SANS)
    text(s, 0.82, 3.10, 2.45, 0.9,
         ["7 source files", "4,715 Python", "603 Arduino C++"], size=10.5,
         color=RULE, spacing=1.15)
    text(s, 0.82, 4.18, 2.45, 0.4, "one laptop, one MCU", size=9.5,
         color=MUTE, italic=True)

    text(s, 3.75, 1.74, 5.0, 0.3, "Where the lines sit", size=11, bold=True,
         color=INK)
    files = [("human_tracker.py", 3065, "vision, gating, control, HUD"),
             ("esp32_ugv_firmware.ino", 603, "motor loop, failsafe"),
             ("openvino_pose_engine.py", 516, "pose graph, results"),
             ("auto_tuner.py", 412, "nudges, freezes, JSON"),
             ("learners.py", 386, "motor model, memory"),
             ("imu.py", 221, "gyro and magnetometer"),
             ("convert_openvino_int8.py", 114, "NNCF calibration")]
    x0, bar_x, bar_max = 3.75, 7.05, 4.25
    y = 2.12
    scale = bar_max / 3065.0
    for name, loc, role in files:
        text(s, x0, y + 0.01, 3.10, 0.22, name, size=9.5, bold=True, color=INK,
             font=MONO)
        text(s, x0, y + 0.21, 3.10, 0.20, role, size=8.5, color=MUTE)
        rect(s, bar_x, y + 0.12, bar_max, 0.17, fill=PAPER)
        rect(s, bar_x, y + 0.12, max(loc * scale, 0.05), 0.17,
             fill=BLUE if loc > 500 else BLUE_D)
        text(s, 11.55, y + 0.05, 1.22, 0.26, f"{loc:,}", size=9.5, bold=True,
             color=SLATE, font=MONO, align=PP_ALIGN.RIGHT)
        y += 0.55

    text(s, 0.55, 6.52, 12.23, 0.42,
         "One Python process on the laptop and 603 lines on the ESP32 are the whole "
         "runtime. 1,527 lines of test code re-exec the production functions, so the "
         "shipped code is what is measured.", size=10, color=SLATE, spacing=1.05)

    footer(s, "5,318 lines  ·  no GPU  ·  no cloud  ·  two processes")
    return s


# --------------------------------------------------------- 3. measured results
def slide_measured(prs, number):
    s = new_slide(prs)
    slide_chrome(s, "MEASURED", "What the Benchmarks Actually Show", number)

    tiles = [("13.5 ms", "lite pose median, n = 40", BLUE),
             ("≈74 FPS", "pose-only ceiling, CPU", BLUE),
             ("≥20 FPS", "full pipeline at 480×360", BLUE),
             ("25.4 → 13.0 ms", "INT8 cut on one session", AMBER),
             ("≤7.0 px", "INT8 landmark median", AMBER),
             ("90.0°", "sweep held through dropout", BLUE)]
    xs = [0.55, 4.72, 8.89]
    ys = [1.72, 3.46]
    for k, (big, cap, accent) in enumerate(tiles):
        x, y = xs[k % 3], ys[k // 3]
        rect(s, x, y, 3.94, 1.58, fill=PAPER)
        rect(s, x, y, 0.055, 1.58, fill=accent)
        size = 27 if len(big) <= 9 else 21
        text(s, x + 0.22, y + 0.26, 3.5, 0.55, big, size=size, bold=True,
             color=INK, font=MONO)
        text(s, x + 0.22, y + 1.00, 3.45, 0.4, cap, size=10, color=SLATE)

    rect(s, 0.55, 5.42, 12.23, 0.94, fill=WHITE, line=RULE)
    text(s, 0.80, 5.58, 11.7, 0.8,
         ["Two latency series are published with provenance, not averaged: 13.5 ms "
          "median on this workspace, 25.4 ms in the earlier documented session. "
          "Both clear the 50 ms budget, and every claim here is scoped to the "
          "i3-1005G1 class of laptop."],
         size=10.5, color=SLATE, spacing=1.12)

    footer(s, "NFR-1: ≤ 50 ms pose latency  ·  NFR-2: ≥ 20 FPS  ·  both met")
    return s


# --------------------------------------------------------------- 4. scope
def slide_scope(prs, number):
    s = new_slide(prs)
    slide_chrome(s, "USE CASES, STATED PLAINLY", "What This Robot Is Really For",
                 number)

    rect(s, 0.55, 1.70, 12.23, 1.72, fill=INK)
    rect(s, 0.55, 1.70, 0.08, 1.72, fill=AMBER)
    text(s, 0.95, 1.94, 11.5, 1.30,
         ["This robot has no use case in the real world. It is built to learn, and "
          "to show the communication between hardware and AI, computer vision and "
          "machine learning."],
         size=19, color=WHITE, italic=True, spacing=1.15,
         anchor=MSO_ANCHOR.MIDDLE)

    cols = [("What it demonstrates",
             ["A camera frame becomes a skeleton, the skeleton becomes a "
              "confidence score, and the score becomes PWM on two H-bridges.",
              "Pose inference on a CPU, gated so a single frame can never lock.",
              "A host and a microcontroller sharing one authority split, not two."]),
            ("Why it is honest",
             ["Every number is traced to a source file or a dated test run.",
              "Limits are stated as limits: no depth, no obstacle sensing, no "
              "multi-person handling.",
              "The tuner is allowed to reject its own nudges."]),
            ("What it is not",
             ["Not a product, and not a delivery robot.",
              "Not evaluated outside this one campaign.",
              "Not a stand-in for a lidar stack or a commercial follower."])]
    x = 0.55
    for head, lines in cols:
        text(s, x, 3.66, 3.85, 0.3, head, size=11, bold=True, color=BLUE_D)
        rect(s, x, 3.98, 3.85, 0.02, fill=RULE)
        blk = text(s, x, 4.12, 3.85, 2.4, ["•  " + l for l in lines], size=10.5,
                   color=SLATE, spacing=1.12, space_after=7)
        for par in blk.text_frame.paragraphs:
            par._pPr.set("marL", "182880")
            par._pPr.set("indent", "-182880")
        x += 4.19

    footer(s, "A teaching platform for the hardware-to-AI path")
    return s


# --------------------------------------------------------------- renumbering
def renumber(prs, only=None):
    """Rewrite the page numerals, keeping their formatting."""
    for i, slide in enumerate(prs.slides, start=1):
        if only is not None and slide.slide_id not in only:
            continue
        want = f"{i:02d}"
        for sh in slide.shapes:
            if not sh.has_text_frame:
                continue
            txt = sh.text_frame.text.strip()
            if len(txt) <= 3 and txt.isdigit():
                runs = [r for p in sh.text_frame.paragraphs for r in p.runs]
                if runs:
                    runs[0].text = want
                    for extra in runs[1:]:
                        extra.text = ""
                else:
                    sh.text_frame.text = want


def main():
    prs = Presentation(DECK)
    original = {s.slide_id for s in prs.slides}

    hardware = slide_hardware(prs, "05")
    insert_at(prs, hardware, 4)

    code = slide_code(prs, "07")
    insert_at(prs, code, 6)

    measured = slide_measured(prs, "13")
    insert_at(prs, measured, 12)

    scope = slide_scope(prs, "15")
    insert_at(prs, scope, 14)

    renumber(prs, only=original)
    prs.save(DECK)
    print("slides now:", len(prs.slides))


if __name__ == "__main__":
    main()
