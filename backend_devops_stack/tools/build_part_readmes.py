"""Write every part README from tools/parts.yaml (intro and outcomes) and tools/roadmap.yaml
(chapter table). Chapter times come from each chapter's Time line, or a default for chapters
not yet written.

Usage, from inside backend_devops_stack/:  python tools/build_part_readmes.py [--check]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "book"


def render(pi: int, part: dict, meta: dict) -> str:
    rows = []
    for ci, (slug, title, track) in enumerate(part["chapters"], 1):
        readme = BOOK / part["id"] / slug / "README.md"
        tname = "Core" if track == "C" else "Deep"
        time = "~15 min" if track == "C" else "~20 min"
        if readme.exists():
            m = re.search(r"Time: (~\d+ min)", readme.read_text())
            if m:
                time = m.group(1)
        rows.append(f"| {pi}.{ci} | [{title}]({slug}/README.md) | {tname} | {time} |")
    outcomes = "\n".join(f"- {o}" for o in meta["outcomes"])
    roadmaps = meta.get("roadmaps")
    serves = f"\n\nRoadmaps this part serves: {roadmaps}." if roadmaps else ""
    deep = [f"{pi}.{ci}" for ci, c in enumerate(part["chapters"], 1) if c[2] == "D"]
    fast = (f"On the fast track, read the Core chapters and skip the Deep ones ({', '.join(deep)}) until you need them; "
            "no Core chapter depends on a Deep one." if deep else "Every chapter in this part is on the fast track.")
    return (f"# Part {pi}: {part['title']}\n\n{meta['intro'].strip()}{serves}\n\n## What you will be able to do\n\n"
            f"{outcomes}\n\n## Chapters\n\n| # | Chapter | Track | Time |\n| --- | --- | --- | --- |\n"
            + "\n".join(rows) + f"\n\n{fast}\n")


def main() -> int:
    parts = yaml.safe_load((ROOT / "tools" / "roadmap.yaml").read_text())["parts"]
    metas = yaml.safe_load((ROOT / "tools" / "parts.yaml").read_text())
    stale = []
    for pi, part in enumerate(parts):
        text = render(pi, part, metas[part["id"]])
        path = BOOK / part["id"] / "README.md"
        if not path.exists() or path.read_text() != text:
            stale.append(path)
            if "--check" not in sys.argv:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    if "--check" in sys.argv and stale:
        for p in stale:
            print("stale:", p.relative_to(ROOT))
        return 1
    print(f"build_part_readmes: {len(parts)} parts, {len(stale)} {'stale' if '--check' in sys.argv else 'written'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
