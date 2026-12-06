#!/usr/bin/env python3
"""Fail fast if any inline <script> in the SPA template has a JS syntax error.

The frontend is one large Jinja template; a single stray backtick breaks the
whole app. Uses `node --check` per script block (Node is preinstalled on CI).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = [ROOT / "fpl_optimizer" / "templates" / "web.html"]
JS_FILES = sorted((ROOT / "fpl_optimizer" / "static").rglob("*.js"))


def main() -> int:
    node = shutil.which("node")
    if not node:
        print("node not found — skipping JS syntax check")
        return 0
    failures = 0
    blocks: list[tuple[str, str]] = []
    for t in TEMPLATES:
        html = t.read_text(encoding="utf-8")
        for i, m in enumerate(re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)):
            line = html.count("\n", 0, m.start()) + 1
            blocks.append((f"{t.name}:{line} (block {i})", m.group(1)))
    for f in JS_FILES:
        blocks.append((str(f.relative_to(ROOT)), f.read_text(encoding="utf-8")))
    with tempfile.TemporaryDirectory() as d:
        for name, code in blocks:
            p = Path(d) / "block.js"
            p.write_text(code, encoding="utf-8")
            r = subprocess.run([node, "--check", str(p)], capture_output=True, text=True)
            if r.returncode != 0:
                failures += 1
                print(f"✗ {name}\n{r.stderr.strip()[:800]}\n")
    print(f"checked {len(blocks)} script blocks — {failures} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
