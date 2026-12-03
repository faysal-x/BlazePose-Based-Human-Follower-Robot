#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
render_mermaid_diagrams.py — render the report's Mermaid diagrams to PNG.

Sources are extracted from generate_ultron_thesis.py (MER1 / MER2 string
literals), so a rendered image can never drift from the fenced code block
printed in the report. Rendering uses the mermaid.ink service (the same
mermaid-cli pipeline, hosted); if offline, regenerate locally with:
    npx -y @mermaid-js/mermaid-cli -i diagram.mmd -o out.png

Outputs (project root):
    mermaid_fsm_handoff.png     — dual-model acquisition hand-off FSM
    mermaid_control_cycle.png   — end-to-end UDP control sequence diagram
"""

import ast
import base64
import pathlib
import sys
import urllib.request
from urllib.parse import quote

ROOT = pathlib.Path(__file__).resolve().parent
GENERATOR = ROOT / "generate_ultron_thesis.py"

DIAGRAMS = {
    "MER1": ("mermaid_fsm_handoff.png", 1600),
    "MER2": ("mermaid_control_cycle.png", 1600),
}


def extract_mermaid_literals(path):
    """Pull the MER1/MER2 module-level string constants out of the AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if (isinstance(t, ast.Name) and t.id in DIAGRAMS and
                    isinstance(node.value, ast.Constant) and
                    isinstance(node.value.value, str)):
                found[t.id] = node.value.value
    missing = set(DIAGRAMS) - set(found)
    if missing:
        sys.exit(f"could not find Mermaid literals in generator: {sorted(missing)}")
    return found


def render_png(src, out_name, width):
    # Standard base64, percent-encoded for URL safety: the diagrams contain
    # non-ASCII (arrows, approx signs) whose base64 includes '+' and '/',
    # which urlsafe encodings and raw paths both mishandle on mermaid.ink.
    b64 = base64.b64encode(src.encode("utf-8")).decode("ascii")
    url = (f"https://mermaid.ink/img/{quote(b64, safe='')}"
           f"?type=png&width={width}&scale=2&theme=default")
    req = urllib.request.Request(
        url, headers={
            "User-Agent": "Mozilla/5.0 (X11; Fedora; Linux x86_64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/126.0 Safari/537.36",
        })
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        sys.exit(f"{out_name}: service returned non-PNG payload "
                 f"({len(data)} bytes)")
    out = ROOT / out_name
    out.write_bytes(data)
    print(f"rendered {out_name}: {len(data):,} bytes")


def main():
    sources = extract_mermaid_literals(GENERATOR)
    for var, (out_name, width) in DIAGRAMS.items():
        render_png(sources[var], out_name, width)


if __name__ == "__main__":
    main()
