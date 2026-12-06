"""Legg til en oppføring øverst i CHANGELOG.json.

Bruk:  python scripts/changelog_add.py --category platform \
         --title-no "…" --title-en "…" --body-no "…" --body-en "…" [--date 2026-12-06]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "CHANGELOG.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=["feature", "polish", "fix", "platform", "editorial"])
    ap.add_argument("--title-no", required=True)
    ap.add_argument("--title-en", required=True)
    ap.add_argument("--body-no", required=True)
    ap.add_argument("--body-en", required=True)
    ap.add_argument("--date", default=dt.date.today().isoformat())
    a = ap.parse_args()
    a.body_no, a.body_en = (b.replace("\\n", "\n") for b in (a.body_no, a.body_en))
    data = json.loads(PATH.read_text(encoding="utf-8"))
    data["entries"].insert(0, {
        "date": a.date, "category": a.category,
        "title_no": a.title_no, "title_en": a.title_en,
        "body_no": a.body_no, "body_en": a.body_en,
    })
    PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"added: {a.title_no}")


if __name__ == "__main__":
    main()
