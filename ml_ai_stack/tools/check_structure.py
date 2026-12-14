"""Static checks for every part and chapter. Fast: runs no chapter code.

Checks
- each part has README.md, placement.yaml and checkpoint.yaml
- each chapter has README.md, exercises.md, quiz.yaml
- the README header states the track (Core or Deep) and has the required sections
- quiz.yaml: >= 5 questions with a valid answer index and an explanation,
  >= 5 flashcards, and no answer position holding more than two thirds of a
  quiz of 6 or more questions (so "always pick B" cannot pass)
- if src/ or solutions/ exists, tests/ exists and has at least 5 test functions
- Python module names in src/ and solutions/ are unique across the whole book
- relative links in every Markdown file point at files that exist
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from bookutil import BOOK, ROOT, chapters  # noqa: E402

REQUIRED_SECTIONS = ["## Why this matters", "## Summary", "## References"]
TRACK = re.compile(r"Track:\s*\*\*(Core|Deep)\*\*")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def check_quiz(path: Path, errors: list[str], min_q: int = 5, min_cards: int = 5, need_cards=True):
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        errors.append(f"{path}: invalid YAML: {e}")
        return
    qs = data.get("quiz", [])
    if len(qs) < min_q:
        errors.append(f"{path}: needs >= {min_q} quiz questions, has {len(qs)}")
    for i, q in enumerate(qs):
        ch = q.get("choices", [])
        if not q.get("q") or len(ch) < 2 or not isinstance(q.get("answer"), int) \
                or not 0 <= q["answer"] < len(ch) or not q.get("why"):
            errors.append(f"{path}: question {i + 1} malformed (needs q, choices, answer index, why)")
    answers = [q.get("answer") for q in qs]
    if len(answers) >= 6:
        top = max(set(answers), key=answers.count)
        if answers.count(top) * 3 > len(answers) * 2:
            errors.append(f"{path}: {answers.count(top)} of {len(answers)} answers are index {top}; spread the positions")
    if need_cards:
        cards = data.get("cards", [])
        if len(cards) < min_cards:
            errors.append(f"{path}: needs >= {min_cards} flashcards, has {len(cards)}")
        for i, c in enumerate(cards):
            if not c.get("front") or not c.get("back"):
                errors.append(f"{path}: card {i + 1} needs front and back")


def main() -> int:
    errors: list[str] = []
    for part in sorted(BOOK.glob("[0-9][0-9]-*")):
        if (part / "TODO.md").exists():
            continue  # planned part, not written yet
        for f in ("README.md", "placement.yaml", "checkpoint.yaml"):
            if not (part / f).exists():
                errors.append(f"{part}: missing {f}")
        for f in ("placement.yaml", "checkpoint.yaml"):
            if (part / f).exists():
                check_quiz(part / f, errors, min_q=8, need_cards=False)

    modules: dict[str, list[Path]] = defaultdict(list)
    for ch in chapters():
        for f in ("README.md", "exercises.md", "quiz.yaml"):
            if not (ch / f).exists():
                errors.append(f"{ch}: missing {f}")
        text = (ch / "README.md").read_text(encoding="utf-8")
        if not TRACK.search(text[:1500]):
            errors.append(f"{ch}/README.md: header must contain 'Track: **Core**' or 'Track: **Deep**'")
        for s in REQUIRED_SECTIONS:
            if s not in text:
                errors.append(f"{ch}/README.md: missing section '{s}'")
        if (ch / "quiz.yaml").exists():
            check_quiz(ch / "quiz.yaml", errors)
        has_code = any((ch / d).is_dir() and any((ch / d).glob("*.py")) for d in ("src", "solutions"))
        if has_code:
            tests = list((ch / "tests").glob("test_*.py")) if (ch / "tests").is_dir() else []
            n = sum(len(re.findall(r"^def test_", t.read_text(encoding="utf-8"), re.M)) for t in tests)
            if n < 5:
                errors.append(f"{ch}: has code but only {n} test functions (need >= 5)")
        for d in ("src", "solutions"):
            for py in (ch / d).glob("*.py") if (ch / d).is_dir() else []:
                modules[py.stem].append(py)

    for name, paths in modules.items():
        if len(paths) > 1:
            errors.append(f"module name '{name}' used more than once: " + ", ".join(map(str, paths)))

    for md in ROOT.rglob("*.md"):
        if any(p in md.parts for p in (".git", "venv", ".venv", "node_modules")):
            continue
        text = re.sub(r"^```.*?^```", "", md.read_text(encoding="utf-8"), flags=re.S | re.M)
        for target in LINK.findall(text):
            if re.match(r"^(https?:|mailto:|#)", target):
                continue
            path = target.split("#")[0]
            if path and not (md.parent / path).exists():
                errors.append(f"{md.relative_to(ROOT)}: broken link -> {target}")

    for e in errors:
        print(e)
    print(f"check_structure: {len(chapters())} chapters, {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
