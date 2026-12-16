"""Check the Backend and DevOps book against its rules (see CONTRIBUTING.md).

Usage, from inside backend_devops_stack/:
    python tools/check_book.py            # structure, quizzes, exercises, local links
    python tools/check_book.py --urls     # also list every external URL (for a manual or online check)

Exits non-zero and prints every problem it finds.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "book"
REQUIRED_SECTIONS = ["## Why this matters", "## The essentials", "## Production checklist",
                     "## Common mistakes", "## Summary", "## Go deeper"]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
URL = re.compile(r"https?://[^\s)>\]\"'`]+")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def load_roadmap() -> list[dict]:
    return yaml.safe_load((ROOT / "tools" / "roadmap.yaml").read_text())["parts"]


def check_links(md_path: Path, text: str, problems: list[str]) -> None:
    # Ignore links inside fenced code blocks.
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    for target in LINK.findall(prose):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue
        path = target.split("#")[0]
        if path and not (md_path.parent / path).exists():
            problems.append(f"{md_path.relative_to(ROOT)}: broken link {target}")


def check_quiz(path: Path, problems: list[str]) -> None:
    rel = path.relative_to(ROOT)
    if not path.exists():
        problems.append(f"{rel}: missing")
        return
    data = yaml.safe_load(path.read_text()) or {}
    quiz, cards = data.get("quiz") or [], data.get("cards") or []
    if len(quiz) < 5:
        problems.append(f"{rel}: needs >= 5 quiz questions, has {len(quiz)}")
    if len(cards) < 5:
        problems.append(f"{rel}: needs >= 5 flashcards, has {len(cards)}")
    for i, q in enumerate(quiz, 1):
        if not {"q", "choices", "answer", "why"} <= set(q):
            problems.append(f"{rel}: question {i} needs q, choices, answer, why")
            continue
        if not (isinstance(q["answer"], int) and 0 <= q["answer"] < len(q["choices"])):
            problems.append(f"{rel}: question {i} answer index out of range")
        if len(q["choices"]) < 3 or len(set(q["choices"])) != len(q["choices"]):
            problems.append(f"{rel}: question {i} needs >= 3 distinct choices")
    for i, c in enumerate(cards, 1):
        if not (c.get("front") and c.get("back")):
            problems.append(f"{rel}: card {i} needs front and back")


def check_exercises(path: Path, problems: list[str]) -> None:
    rel = path.relative_to(ROOT)
    if not path.exists():
        problems.append(f"{rel}: missing")
        return
    n = len(re.findall(r"^\d+\. \*\*", path.read_text(), flags=re.M))
    if not 3 <= n <= 6:
        problems.append(f"{rel}: needs 3 to 6 numbered exercises ('1. **Easy: ...**'), has {n}")


def main() -> int:
    problems: list[str] = []
    urls: set[str] = set()
    parts = load_roadmap()
    listed_parts = {p["id"] for p in parts}
    for d in BOOK.iterdir():
        if d.is_dir() and d.name not in listed_parts:
            problems.append(f"book/{d.name}: folder not in roadmap.yaml")

    for pi, part in enumerate(parts):
        pdir = BOOK / part["id"]
        preadme = pdir / "README.md"
        if not preadme.exists():
            problems.append(f"book/{part['id']}/README.md: missing")
            continue
        ptext = preadme.read_text()
        check_links(preadme, ptext, problems)
        urls.update(URL.findall(ptext))
        slugs = [c[0] for c in part["chapters"]]
        for d in pdir.iterdir():
            if d.is_dir() and d.name not in slugs:
                problems.append(f"book/{part['id']}/{d.name}: folder not in roadmap.yaml")
        for ci, (slug, title, track) in enumerate(part["chapters"], 1):
            cdir = pdir / slug
            readme = cdir / "README.md"
            rel = readme.relative_to(ROOT)
            if f"({slug}/README.md)" not in ptext:
                problems.append(f"book/{part['id']}/README.md: does not link chapter {slug}")
            if not readme.exists():
                problems.append(f"{rel}: missing")
                continue
            text = readme.read_text()
            number = f"{pi}.{ci}"
            first = text.splitlines()[0] if text else ""
            if first != f"# {number} {title}":
                problems.append(f"{rel}: first line should be '# {number} {title}', is '{first}'")
            want_track = "Core" if track == "C" else "Deep"
            if f"Track: **{want_track}**" not in text:
                problems.append(f"{rel}: missing 'Track: **{want_track}**' line")
            for sec in REQUIRED_SECTIONS:
                if not re.search(rf"^{re.escape(sec)}\b", text, flags=re.M):
                    problems.append(f"{rel}: missing section '{sec}'")
            if EMOJI.search(text):
                problems.append(f"{rel}: contains emoji")
            if "quiz.yaml" not in text or "exercises.md" not in text:
                problems.append(f"{rel}: should point to quiz.yaml and exercises.md")
            check_links(readme, text, problems)
            urls.update(URL.findall(text))
            check_quiz(cdir / "quiz.yaml", problems)
            check_exercises(cdir / "exercises.md", problems)
            # Every chapter carries a playable level; npm run check-levels in ../server proves it works.
            if not (cdir / "level.yaml").exists():
                problems.append(f"{(cdir / 'level.yaml').relative_to(ROOT)}: missing (see CONTRIBUTING.md, Levels)")
            ex = cdir / "exercises.md"
            if ex.exists():
                check_links(ex, ex.read_text(), problems)

    for extra in ["README.md", "CONTRIBUTING.md", "GLOSSARY.md", "tutor/TUTOR.md"]:
        p = ROOT / extra
        if p.exists():
            check_links(p, p.read_text(), problems)

    if "--urls" in sys.argv:
        for u in sorted(urls):
            print(u.rstrip(".,;:"))
    for p in problems:
        print("PROBLEM:", p)
    n_ch = sum(len(p["chapters"]) for p in parts)
    print(f"check_book: {len(parts)} parts, {n_ch} chapters, {len(urls)} distinct URLs, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
