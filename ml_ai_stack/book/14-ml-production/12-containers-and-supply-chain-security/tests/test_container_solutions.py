import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "solutions"))
sys.path.insert(0, str(HERE / "src"))
from container_solutions import build_context, rebuild_cost, release_gate, scan_history
from toy_image import Step, copy_step, run_step

BASE = Step("FROM", "python:3.12-slim", sizes=(("/base", 100),))


def test_build_context():
    paths = [".git/config", "data/raw.csv", "src/app.py", ".env"]
    assert build_context(paths, [".git", ".env", "data/*.csv"]) == ["src/app.py"]


def test_rebuild_cost_order_matters():
    def good(code):
        return [BASE, copy_step("COPY req .", {"/r": ("numpy", 1)}), run_step("RUN pip install", {"/site": 300}),
                copy_step("COPY src .", {"/a.py": (code, 1)})]

    def careless(code):
        return [BASE, copy_step("COPY . .", {"/r": ("numpy", 1), "/a.py": (code, 1)}), run_step("RUN pip install", {"/site": 300})]

    assert rebuild_cost(good("v1"), good("v2")) == 1
    assert rebuild_cost(careless("v1"), careless("v2")) == 302


def test_scan_history():
    v = ['x = 1\n', 'key = "AKIAABCDEFGHIJKLMNOP"\n', 'key = os.environ["K"]\n']
    r = scan_history(v)
    assert r == [{"rule": "aws_access_key", "excerpt": "AKIAAB...", "first_version": 1, "still_present": False}]


GOOD = "FROM python:3.12-slim\nUSER app\n"


def test_release_gate():
    assert release_gate(GOOD, "numpy==2.0.0\n") == (True, [])
    ok, why = release_gate("FROM python\nUSER app\n", "numpy==2.0.0\n")
    assert not ok and len(why) == 1
    ok, why = release_gate(GOOD, "fastlib==2.0.0\n", "high")
    assert not ok and "TOY-0001" in why[0]
    assert release_gate(GOOD, "fastlib==2.4.0\n", "high")[0]
