"""Collect every chapter's flashcards into one Anki-importable deck.

Output: flashcards/brainzap.tsv  (columns: front, back, tags)
Import in Anki: File > Import, choose the file, field separator Tab,
map field 1 to Front, field 2 to Back, field 3 to Tags.

Usage: python tools/build_flashcards.py [--check]
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from bookutil import ROOT, chapters  # noqa: E402

OUT = ROOT / "flashcards" / "brainzap.tsv"


def clean(s: str) -> str:
    return " ".join(str(s).split()).replace("\t", " ")


def build() -> str:
    lines = ["#separator:tab", "#html:false", "#tags column:3"]
    for ch in chapters():
        q = ch / "quiz.yaml"
        if not q.exists():
            continue
        data = yaml.safe_load(q.read_text(encoding="utf-8")) or {}
        tag = f"brainzap::{ch.parent.name}::{ch.name}"
        for c in data.get("cards", []):
            lines.append(f"{clean(c['front'])}\t{clean(c['back'])}\t{tag}")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    text = build()
    if "--check" in argv:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print("flashcards/brainzap.tsv is stale: run python tools/build_flashcards.py")
            return 1
        print("build_flashcards: up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"build_flashcards: wrote {text.count(chr(10)) - 3} cards to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
