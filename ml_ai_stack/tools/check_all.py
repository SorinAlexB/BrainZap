"""Run every check the CI runs, in order. Use this before every commit.

  python tools/check_all.py              everything
  python tools/check_all.py --fast       skip executing notebooks
  python tools/check_all.py book/01-...  only one part or chapter (tests + code blocks)
  python tools/check_all.py --outputs-advisory
                                         report pasted-output differences without failing (CI)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(cmd: list[str]) -> bool:
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def main(argv: list[str]) -> int:
    fast = "--fast" in argv
    md_flags = ["--outputs-advisory"] if "--outputs-advisory" in argv else []
    targets = [a for a in argv if not a.startswith("--")]
    ok = True
    ok &= run([PY, "tools/check_structure.py"])
    ok &= run([PY, "tools/build_flashcards.py", "--check"])
    ok &= run([PY, "tools/build_roadmap.py", "--check"])
    ok &= run([PY, "tools/build_notebooks.py", "--check", *targets] + ([] if fast else ["--execute"]))
    if targets:
        readmes = [str(p) for t in targets for p in Path(t).rglob("README.md") if p.parent.parent.name[:2].isdigit()]
        ok &= run([PY, "tools/run_markdown.py", *md_flags, *readmes])
        ok &= run([PY, "-m", "pytest", *targets])
    else:
        ok &= run([PY, "tools/run_markdown.py", *md_flags])
        ok &= run([PY, "-m", "pytest"])
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
