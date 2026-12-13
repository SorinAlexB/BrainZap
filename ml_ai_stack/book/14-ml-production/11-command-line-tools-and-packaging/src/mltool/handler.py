"""A serverless-style function: handler(event, context) -> {"statusCode": ..., "body": ...}.

Function-as-a-service platforms call a function like this once per event. The model is loaded lazily
at module level, so the first call in a fresh container pays for loading (a cold start) and later
calls in the same container reuse it (warm calls).
"""
from __future__ import annotations

import json
import math
import os

from mltool import mlib

_BUNDLE: dict | None = None
LOADS = 0                      # how many times the model file was read, for the demonstration


def reset() -> None:
    """Forget the cached model: what a brand-new container looks like."""
    global _BUNDLE, LOADS
    _BUNDLE, LOADS = None, 0


def _bundle() -> dict:
    global _BUNDLE, LOADS
    if _BUNDLE is None:
        _BUNDLE = mlib.load_model(os.environ.get("MLTOOL_MODEL", "model.joblib"))
        LOADS += 1
    return _BUNDLE


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "body": json.dumps(body)}


def handler(event: dict, context: object = None) -> dict:
    """Predict for one event like {"weight": 80}. 400 for bad input, 500 for our own failure."""
    try:
        bundle = _bundle()
    except Exception as e:                                   # the model could not be loaded: not the caller's fault
        return _response(500, {"error": f"model unavailable: {type(e).__name__}"})
    if not isinstance(event, dict):
        return _response(400, {"error": "event must be an object"})
    values = []
    for name in bundle["features"]:
        if name not in event:
            return _response(400, {"error": f"missing key {name!r}"})
        v = event[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return _response(400, {"error": f"{name!r} must be a finite number, got {v!r}"})
        values.append(float(v))
    return _response(200, {bundle["target"]: round(mlib.predict(bundle, values), 2)})
