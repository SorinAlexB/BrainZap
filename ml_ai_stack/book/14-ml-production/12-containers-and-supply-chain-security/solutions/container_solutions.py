"""Solutions for chapter 14.12."""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from secure_ops import scan_text
from toy_image import SEVERITY, build, lint_dockerfile, parse_requirements, scan


def build_context(paths, patterns):
    """Keep the paths that match no ignore pattern (a pattern also matches below a directory it names)."""
    def ignored(p):
        return any(fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(p, pat.rstrip("/") + "/*") for pat in patterns)
    return [p for p in paths if not ignored(p)]


def rebuild_cost(old_steps, new_steps):
    cache: set[str] = set()
    build(old_steps, cache)
    return sum(layer.size_mb for layer in build(new_steps, cache).layers if not layer.cached)


def scan_history(versions):
    first: dict[tuple[str, str], int] = {}
    for i, text in enumerate(versions):
        for _, rule, excerpt in scan_text(text):
            first.setdefault((rule, excerpt), i)
    latest = {(rule, excerpt) for _, rule, excerpt in scan_text(versions[-1])}
    return [{"rule": r, "excerpt": e, "first_version": i, "still_present": (r, e) in latest}
            for (r, e), i in sorted(first.items(), key=lambda kv: kv[1])]


def release_gate(dockerfile_text, requirements_text, fail_on="high"):
    reasons = [f"line {ln}: {msg}" for ln, rule, msg in lint_dockerfile(dockerfile_text) if rule in {"D1", "D3", "D7"}]
    findings = scan(parse_requirements(requirements_text))
    reasons += [f"{f['package']} {f['installed']}: {f['id']} ({f['severity']})"
                for f in findings if SEVERITY[f["severity"]] >= SEVERITY[fail_on]]
    return (not reasons, reasons)
