"""The MLOps hierarchy of needs as a scored checklist, for chapter 14.9.

Four levels, each resting on the one below: a DevOps foundation, an automated flow of
data, platform automation, and MLOps proper. The items are one reasonable checklist, not
a standard; change them to fit your organisation.
"""
from __future__ import annotations

LEVELS: list[tuple[str, list[str]]] = [
    ("devops", ["code_in_version_control", "tests_run_on_every_change", "one_command_setup",
                "deploys_are_scripted", "infrastructure_as_code"]),
    ("data_flow", ["ingestion_is_scheduled", "datasets_are_versioned", "data_checks_run_automatically",
                   "same_feature_code_in_training_and_serving"]),
    ("platform", ["training_launches_from_code", "models_live_in_a_registry",
                  "pipeline_runs_without_a_human"]),
    ("mlops", ["retraining_has_triggers", "candidates_pass_gates_and_staged_release",
               "live_metrics_feed_the_next_training", "rollback_is_automatic"]),
]


def hierarchy_report(checklist: dict[str, bool]) -> dict:
    """Score a yes/no checklist per level and name the lowest incomplete level.

    Items missing from `checklist` count as "no". Returns
    {"scores": {level: fraction done}, "lowest_incomplete": level or None,
     "missing": [items still to do in that level],
     "built_on_sand": [higher levels that already have items done while a lower level is incomplete]}.
    """
    unknown = set(checklist) - {item for _, items in LEVELS for item in items}
    if unknown:
        raise ValueError(f"unknown checklist items: {sorted(unknown)}")
    scores, lowest, missing = {}, None, []
    sand = []
    for level, items in LEVELS:
        done = [i for i in items if checklist.get(i, False)]
        scores[level] = len(done) / len(items)
        if lowest is None and len(done) < len(items):
            lowest, missing = level, [i for i in items if i not in done]
        elif lowest is not None and done:
            sand.append(level)
    return {"scores": scores, "lowest_incomplete": lowest, "missing": missing, "built_on_sand": sand}
