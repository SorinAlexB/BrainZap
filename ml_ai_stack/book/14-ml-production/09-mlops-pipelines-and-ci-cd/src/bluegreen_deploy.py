"""Blue-green switching and deployment tests (contract and smoke), for chapter 14.9."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable

from jsonschema import Draft202012Validator


class Environment:
    """One complete copy of the service: a version, a status and a handler."""

    def __init__(self, name: str):
        self.name = name
        self.version: str | None = None
        self.status = "empty"            # empty -> deploying -> ready
        self.handler: Callable[[dict], dict] | None = None

    def begin_deploy(self, version: str) -> None:
        self.version, self.status, self.handler = version, "deploying", None

    def finish_deploy(self, handler: Callable[[dict], dict]) -> None:
        self.handler, self.status = handler, "ready"


class Router:
    """Sends every request to the active environment; `switch` flips it atomically."""

    def __init__(self, handler_v1: Callable[[dict], dict], version: str = "v1"):
        self.envs = {"blue": Environment("blue"), "green": Environment("green")}
        self.envs["blue"].begin_deploy(version)
        self.envs["blue"].finish_deploy(handler_v1)
        self.active = "blue"
        self.previous: str | None = None
        self._lock = threading.Lock()

    @property
    def idle(self) -> str:
        return "green" if self.active == "blue" else "blue"

    def handle(self, request: dict) -> dict:
        with self._lock:
            env = self.envs[self.active]
        assert env.status == "ready" and env.handler is not None, "active environment is not ready"
        out = dict(env.handler(request))
        out["served_by"] = env.version
        return out

    def switch(self) -> None:
        """Make the idle environment active, or refuse if it is not completely deployed."""
        with self._lock:
            target = self.envs[self.idle]
            if target.status != "ready":
                raise RuntimeError(f"{target.name} is {target.status}, not ready")
            self.previous, self.active = self.active, target.name

    def rollback(self) -> None:
        """Switch back to the environment that served before the last switch."""
        with self._lock:
            if self.previous is None:
                raise RuntimeError("nothing to roll back to")
            self.active, self.previous = self.previous, self.active


def contract_errors(response: object, schema: dict) -> list[str]:
    """Messages for every way `response` (parsed JSON) breaks the JSON Schema `schema`."""
    validator = Draft202012Validator(schema)
    return sorted(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in validator.iter_errors(response))


def smoke_test(base_url: str, body: dict, expected: dict, schema: dict, timeout: float = 5.0) -> list[tuple[str, bool, str]]:
    """Send one known request to a deployed service and check every layer.

    Layers: HTTP status 200, a JSON content type, a body that parses, a body that
    matches the schema, and a known input giving the known output. Returns
    (check, passed, detail) rows.
    """
    rows: list[tuple[str, bool, str]] = []
    req = urllib.request.Request(base_url + "/predict", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, ctype, raw = resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return [("status is 200", False, f"HTTP {e.code}")]
    except (urllib.error.URLError, TimeoutError) as e:
        return [("service reachable", False, str(e))]
    rows.append(("status is 200", status == 200, str(status)))
    rows.append(("content type is JSON", ctype.startswith("application/json"), ctype))
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as e:
        rows.append(("body parses as JSON", False, str(e)))
        return rows
    rows.append(("body parses as JSON", True, ""))
    errs = contract_errors(payload, schema)
    rows.append(("body matches the schema", not errs, "; ".join(errs)))
    got = {k: payload.get(k) for k in expected}
    rows.append(("known input gives known output", got == expected, f"got {got}"))
    return rows
