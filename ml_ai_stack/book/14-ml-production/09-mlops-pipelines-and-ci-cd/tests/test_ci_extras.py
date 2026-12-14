"""Tests for chapter 14.9's hierarchy checklist, infrastructure-as-code plan and blue-green code."""
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "06-model-serving" / "src"))

from bluegreen_deploy import Router, contract_errors, smoke_test  # noqa: E402
from devops_hierarchy import LEVELS, hierarchy_report  # noqa: E402
from iac_plan import apply, content_digest, parse_desired, plan  # noqa: E402
from serving import ModelServer  # noqa: E402

# ------------------------------------------------------------------ hierarchy


def test_hierarchy_names_lowest_incomplete_level():
    items = {"code_in_version_control": True, "tests_run_on_every_change": True, "one_command_setup": True}
    r = hierarchy_report(items)
    assert r["lowest_incomplete"] == "devops" and r["scores"]["devops"] == pytest.approx(0.6)
    assert r["missing"] == ["deploys_are_scripted", "infrastructure_as_code"]
    assert r["built_on_sand"] == []


def test_hierarchy_flags_higher_levels_built_on_a_gap():
    full_two = {i: True for lvl, items in LEVELS[:2] for i in items}
    r = hierarchy_report({**full_two, "retraining_has_triggers": True})
    assert r["lowest_incomplete"] == "platform" and r["built_on_sand"] == ["mlops"]
    everything = {i: True for _, items in LEVELS for i in items}
    r = hierarchy_report(everything)
    assert r["lowest_incomplete"] is None and set(r["scores"].values()) == {1.0}
    with pytest.raises(ValueError):
        hierarchy_report({"coffee_machine": True})


# ------------------------------------------------------------------ infrastructure as code

BLOB = b"model-weights-v1"
STORE = {content_digest(BLOB): BLOB}
YAML = f"""
resources:
  - name: m
    type: model
    digest: {content_digest(BLOB)}
  - name: ep
    type: endpoint
    model: m
    replicas: 2
    autoscale: {{min: 2, max: 6}}
"""


def test_plan_creates_in_dependency_order_then_is_idempotent():
    desired, cloud = parse_desired(YAML, STORE), {}
    actions = plan(desired, cloud)
    assert [(a.op, a.name) for a in actions] == [("create", "m"), ("create", "ep")]
    assert apply(actions, desired, cloud) == 2
    assert plan(desired, cloud) == []                   # second apply: nothing to do
    assert apply(plan(desired, cloud), desired, cloud) == 0
    assert cloud == desired


def test_drift_update_and_delete_order():
    desired, cloud = parse_desired(YAML, STORE), {}
    apply(plan(desired, cloud), desired, cloud)
    cloud["ep"]["replicas"] = 5                          # someone edited it by hand
    (action,) = plan(desired, cloud)
    assert action.op == "update" and action.changes == {"replicas": (5, 2)}
    cloud["ep"]["replicas"] = 2
    cloud["old-ep"] = {"type": "endpoint", "model": "m"}
    cloud["old-m"] = {"type": "model", "digest": "sha256:0"}
    cloud["old-ep"]["depends_on"] = []
    cloud["old-m"]["depends_on"] = ["old-ep"]            # contrived: m must be deleted before old-ep
    acts = plan(desired, cloud)
    assert [(a.op, a.name) for a in acts] == [("delete", "old-m"), ("delete", "old-ep")]
    apply(acts, desired, cloud)
    assert cloud == desired


def test_parse_checks_references_and_digests():
    with pytest.raises(ValueError, match="unknown reference"):
        parse_desired("resources:\n  - {name: ep, type: endpoint, model: ghost}\n")
    with pytest.raises(ValueError, match="not in the artifact store"):
        parse_desired(YAML, {})
    with pytest.raises(ValueError, match="duplicate"):
        parse_desired("resources:\n  - {name: a, type: x}\n  - {name: a, type: x}\n")
    with pytest.raises(ValueError, match="cycle"):
        plan(parse_desired("resources:\n  - {name: a, type: x, depends_on: [b]}\n  - {name: b, type: x, depends_on: [a]}\n"), {})


def test_content_digest_changes_with_content():
    assert content_digest(b"a") != content_digest(b"b")
    assert content_digest(b"a") == content_digest(b"a")


# ------------------------------------------------------------------ blue-green

def test_router_switch_and_rollback():
    r = Router(lambda req: {"v": 1}, "v1")
    assert r.handle({})["served_by"] == "v1"
    r.envs["green"].begin_deploy("v2")
    with pytest.raises(RuntimeError, match="deploying"):
        r.switch()
    assert r.handle({})["served_by"] == "v1"             # still the old version while deploying
    r.envs["green"].finish_deploy(lambda req: {"v": 2})
    r.switch()
    assert r.handle({}) == {"v": 2, "served_by": "v2"}
    r.rollback()
    assert r.handle({})["served_by"] == "v1"
    r.rollback()
    assert r.handle({})["served_by"] == "v2"             # rolling back twice flips again
    with pytest.raises(RuntimeError):
        Router(lambda req: {}).rollback()


def test_no_request_is_served_by_a_half_deployed_version():
    r = Router(lambda req: {}, "v1")
    seen, stop = [], threading.Event()

    def hammer():
        while not stop.is_set():
            seen.append(r.handle({})["served_by"])

    t = threading.Thread(target=hammer)
    t.start()
    r.envs["green"].begin_deploy("v2")
    for _ in range(200):
        try:
            r.switch()
            raise AssertionError("switched to an environment that was still deploying")
        except RuntimeError:
            pass
    r.envs["green"].finish_deploy(lambda req: {})
    r.switch()
    stop.set()
    t.join()
    assert set(seen) <= {"v1", "v2"}
    first_v2 = seen.index("v2") if "v2" in seen else len(seen)
    assert "v1" not in seen[first_v2:]                    # one clean cut-over, never back and forth


# ------------------------------------------------------------------ contract and smoke tests

SCHEMA = {"type": "object", "required": ["predictions"],
          "properties": {"predictions": {"type": "array", "items": {"type": "boolean"}}}}


def test_contract_catches_string_booleans():
    assert contract_errors({"predictions": [True, False]}, SCHEMA) == []
    errs = contract_errors({"predictions": ["false"]}, SCHEMA)
    assert errs == ["predictions/0: 'false' is not of type 'boolean'"]
    assert contract_errors({}, SCHEMA) == ["<root>: 'predictions' is a required property"]
    # an accuracy check that compares text passes the broken response, the contract does not
    labels = [False]
    assert all(str(p).lower() == str(y).lower() for p, y in zip(["false"], labels))


def test_smoke_test_passes_good_server_and_names_the_failing_layer():
    good = ModelServer(lambda X: X[:, 0] > 0.5, 1, {"version": "v1"}).start()
    bad = ModelServer(lambda X: np.where(X[:, 0] > 0.5, "true", "false"), 1, {"version": "v2"}).start()
    crash = ModelServer(lambda X: 1 / 0, 1, {"version": "v3"}).start()
    body, expected = {"instances": [[0.9], [0.1]]}, {"predictions": [True, False]}
    try:
        assert all(ok for _, ok, _ in smoke_test(good.url, body, expected, SCHEMA))
        rows = {name: ok for name, ok, _ in smoke_test(bad.url, body, expected, SCHEMA)}
        assert rows["status is 200"] and not rows["body matches the schema"]
        assert smoke_test(crash.url, body, expected, SCHEMA) == [("status is 200", False, "HTTP 500")]
    finally:
        for s in (good, bad, crash):
            s.stop()
    assert smoke_test("http://127.0.0.1:9", body, expected, SCHEMA)[0][:2] == ("service reachable", False)


def test_exercise_risky_actions():
    import pipeline_ci_solutions as sol
    desired, cloud = parse_desired(YAML, STORE), {}
    apply(plan(desired, cloud), desired, cloud)
    assert sol.risky_actions(plan(desired, cloud)) == []
    desired["ep"] = {**desired["ep"], "replicas": 1}            # 2 -> 1 is a 50% drop: allowed
    assert sol.risky_actions(plan(desired, cloud)) == []
    cloud["ep"]["replicas"] = 10
    assert sol.risky_actions(plan(desired, cloud)) == ["ep"]    # 10 -> 1
    del desired["ep"]
    assert sol.risky_actions(plan(desired, cloud)) == ["ep"]    # delete
