import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from toy_image import (Registry, Step, build, copy_step, gate, lint_dockerfile, parse_dockerfile,
                       parse_requirements, run_step, scan)

BASE = Step("FROM", "python:3.12-slim", sizes=(("/base", 100),))


def recipe(code, deps="numpy==2.0.0"):
    return [BASE, copy_step("COPY requirements.txt .", {"/app/requirements.txt": (deps, 1)}),
            run_step("RUN pip install -r requirements.txt", {"/site": 300}),
            copy_step("COPY src /app/src", {"/app/src/a.py": (code, 1)})]


def test_cache_hit_when_nothing_changes():
    cache = set()
    build(recipe("v1"), cache)
    second = build(recipe("v1"), cache)
    assert all(layer.cached for layer in second.layers)


def test_code_change_only_rebuilds_last_layer():
    cache = set()
    build(recipe("v1"), cache)
    second = build(recipe("v2"), cache)
    assert [layer.cached for layer in second.layers] == [True, True, True, False]


def test_dependency_change_invalidates_everything_after_it():
    cache = set()
    build(recipe("v1"), cache)
    second = build(recipe("v1", deps="numpy==2.1.0"), cache)
    assert [layer.cached for layer in second.layers] == [True, False, False, False]


def test_delete_in_later_layer_keeps_size_but_hides_file():
    steps = [BASE, run_step("RUN download", {"/tmp/big": 500}), run_step("RUN rm /tmp/big", deletes=("/tmp/big",))]
    image = build(steps, set())
    assert image.size_mb == 600 and image.visible_size_mb == 100
    chained = build([BASE, run_step("RUN download && rm /tmp/big", {})], set())
    assert chained.size_mb == 100


def test_digest_changes_with_content_and_tags_move():
    reg = Registry()
    a, b = build(recipe("v1"), set()), build(recipe("v2"), set())
    assert a.digest != b.digest
    d1 = reg.push("app", "prod", a)
    pinned = f"app@{d1}"
    reg.push("app", "prod", b)
    assert reg.resolve("app:prod") is b and reg.resolve(pinned) is a


def test_parse_joins_continuations():
    items = parse_dockerfile("# c\nRUN a \\\n  && b\n\nUSER x\n")
    assert items == [(2, "RUN", "a && b"), (5, "USER", "x")]


def test_linter_flags_bad_file_and_passes_good_one():
    bad = "FROM python\nCOPY . .\nENV API_TOKEN=abc\nADD x /x\nRUN pip install -r requirements.txt\n"
    rules = {r for _, r, _ in lint_dockerfile(bad)}
    assert rules == {"D1", "D2", "D3", "D4", "D6", "D7"}
    good = ("FROM python:3.12-slim\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\n"
            "COPY src src\nUSER app\n")
    assert lint_dockerfile(good) == []


def test_scan_and_gate():
    reqs = parse_requirements("fastlib==2.0.0\nimgkit==1.9.5 # ok\nnumpy==2.0.0\n")
    found = scan(reqs)
    assert [f["id"] for f in found] == ["TOY-0001", "TOY-0002"]
    assert not gate(found, "high") and gate(found, "critical") is False
    assert gate([f for f in found if f["severity"] == "medium"], "high")
    with pytest.raises(ValueError):
        parse_requirements("numpy>=2")
