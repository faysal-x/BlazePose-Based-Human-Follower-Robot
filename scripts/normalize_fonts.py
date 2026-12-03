"""normalize_fonts.py (v3) — single-family mandate for UGV_Technical_Report.docx.

- Fixes the v2 detector bug (its lookahead required two consecutive quotes,
  so it never fired).
- Rewrites every <w:rFonts> element with a non-Times New Roman family in any
  word/*.xml part (styles.xml, stylesWithEffects.xml, numbering.xml).
- numbering.xml special case: bullet level glyphs defined with the Symbol
  font use private-use codepoints (e.g. U+F0B7). When the font becomes TNR,
  those are remapped to the standard U+2022 bullet, which Times New Roman
  contains, so bullets keep rendering.
- Theme parts are untouched (fontScheme is unused by any run here).
Exits 1 if any non-TNR font reference remains."""
import re
import shutil
import zipfile
from pathlib import Path

DOCX = Path("UGV_Technical_Report.docx")
FONT = "Times New Roman"
TARGETS = re.compile(r'w:(?:ascii|hAnsi|cs|eastAsia)="(?!Times New Roman)')

def fix_rfonts(match):
    tag = match.group(0)
    # theme fonts would override the explicit family — drop them
    tag = re.sub(r'\s+w:\\w+Theme="[^"]*"', "", tag)
    tag = re.sub(r'(w:(?:ascii|hAnsi|cs|eastAsia))="[^"]*"',
                 lambda m: f'{m.group(1)}="{FONT}"', tag)
    return tag

_PRIVATE_USE = re.compile(r"[\uE000-\uF8FF]")
_LVL_TEXT = re.compile(r'(w:lvlText=")([^"]*)(")')

def normalize_numbering(xml_text):
    xml_text = re.sub(r"<w:rFonts\b[^>]*/?>", fix_rfonts, xml_text)
    def remap_glyph(m):
        glyph = _PRIVATE_USE.sub("\u2022", m.group(2))
        if "\u2022" not in glyph and glyph.strip() == "":
            glyph = "\u2022"
        return m.group(1) + glyph + m.group(3)
    return _LVL_TEXT.sub(remap_glyph, xml_text)

def normalize(xml_text):
    return re.sub(r"<w:rFonts\b[^>]*/?>", fix_rfonts, xml_text)

def audit():
    items = {}
    with zipfile.ZipFile(DOCX) as z:
        for name in z.namelist():
            if not (name.startswith("word/") and name.endswith(".xml")):
                continue
            if name.endswith("theme1.xml"):
                continue
            text = z.read(name).decode("utf-8", errors="ignore")
            fonts = set(re.findall(r'w:ascii="([^"]+)"', text)) | \
                    set(re.findall(r'w:hAnsi="([^"]+)"', text))
            for f in fonts:
                items.setdefault(f, set()).add(name)
    return items

def main():
    tmp = str(DOCX) + ".patched"
    changed = []
    with zipfile.ZipFile(DOCX) as zin, \
            zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            name = item.filename
            if name.startswith("word/") and name.endswith(".xml") \
                    and not name.endswith("theme1.xml"):
                text = data.decode("utf-8")
                if TARGETS.search(text) and "<w:rFonts" in text:
                    if name == "word/numbering.xml":
                        text = normalize_numbering(text)
                    else:
                        text = normalize(text)
                    data = text.encode("utf-8")
                    changed.append(name)
            zout.writestr(item, data)
    shutil.move(tmp, DOCX)
    print("normalized:", ", ".join(changed) if changed else "nothing (already clean)")

    remaining = audit()
    print("font inventory:")
    for f, files in sorted(remaining.items()):
        print(f"  {f}: {', '.join(sorted(files))}")
    bad = {f: files for f, files in remaining.items() if f != FONT}
    if bad:
        print(f"FAILED - non-Times New Roman fonts remain: {bad}")
        raise SystemExit(1)
    print(f"OK - only '{FONT}' referenced in the document.")

if __name__ == "__main__":
    main()
