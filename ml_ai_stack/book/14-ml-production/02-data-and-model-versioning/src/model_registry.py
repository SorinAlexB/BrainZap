"""A minimal model registry with stages, for chapter 14.2.

Versions are immutable records: artifact digest, lineage (code, data, params) and metrics.
Stages are mutable labels that point at versions. At most one version per model is in
"Production" and one in "Staging"; promoting a new one archives the old one. Every
change is appended to an audit log, and the whole registry is one JSON file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

STAGES = ("None", "Staging", "Production", "Archived")
EXCLUSIVE = ("Staging", "Production")   # stages that hold at most one version
ALLOWED = {
    "None": {"Staging", "Archived"},
    "Staging": {"Production", "Archived", "None"},
    "Production": {"Archived"},
    "Archived": {"Staging", "Production"},   # Archived -> Production is a rollback
}


class ModelRegistry:
    """Model versions and their stages, persisted to a JSON file."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
        else:
            self.data = {"models": {}, "log": []}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True))
        os.replace(tmp, self.path)

    def _log(self, event: str, name: str, version: int, **extra) -> None:
        self.data["log"].append({"seq": len(self.data["log"]) + 1, "event": event,
                                 "model": name, "version": version, **extra})

    def register(self, name: str, artifact_digest: str, lineage: dict,
                 metrics: dict | None = None) -> int:
        """Add a new immutable version of model `name` and return its number (1, 2, ...)."""
        required = {"code_commit", "data_digest", "params"}
        if missing := required - lineage.keys():
            raise ValueError(f"lineage is missing {sorted(missing)}")
        versions = self.data["models"].setdefault(name, [])
        v = len(versions) + 1
        versions.append({"version": v, "artifact": artifact_digest, "lineage": lineage,
                         "metrics": metrics or {}, "stage": "None"})
        self._log("register", name, v)
        self._save()
        return v

    def get(self, name: str, version: int) -> dict:
        return self.data["models"][name][version - 1]

    def versions(self, name: str) -> list[dict]:
        return list(self.data["models"].get(name, []))

    def latest(self, name: str, stage: str) -> dict | None:
        """The newest version of `name` in `stage`, or None."""
        found = [v for v in self.data["models"].get(name, []) if v["stage"] == stage]
        return found[-1] if found else None

    def transition(self, name: str, version: int, stage: str, reason: str = "") -> None:
        """Move a version to `stage`; for Staging and Production, archive the previous holder."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        rec = self.get(name, version)
        if stage == rec["stage"]:
            return
        if stage not in ALLOWED[rec["stage"]]:
            raise ValueError(f"cannot move version {version} from {rec['stage']} to {stage}")
        if stage in EXCLUSIVE:
            for other in self.data["models"][name]:
                if other["stage"] == stage:
                    other["stage"] = "Archived"
                    self._log("transition", name, other["version"], to="Archived",
                              reason=f"replaced by version {version}")
        rec["stage"] = stage
        self._log("transition", name, version, to=stage, reason=reason)
        self._save()

    def rollback(self, name: str, reason: str = "rollback") -> int:
        """Put the most recently archived former Production version back into Production."""
        current = self.latest(name, "Production")
        for entry in reversed(self.data["log"]):
            if (entry["model"] == name and entry.get("to") == "Archived"
                    and entry["version"] != (current or {}).get("version")
                    and self._was_production(name, entry["version"], entry["seq"])):
                self.transition(name, entry["version"], "Production", reason=reason)
                return entry["version"]
        raise LookupError(f"no earlier Production version of {name!r} to roll back to")

    def _was_production(self, name: str, version: int, before_seq: int) -> bool:
        return any(e["model"] == name and e["version"] == version and e.get("to") == "Production"
                   for e in self.data["log"] if e["seq"] < before_seq)

    def history(self, name: str) -> list[dict]:
        return [e for e in self.data["log"] if e["model"] == name]
