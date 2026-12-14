"""A client for a deployed model endpoint: POST JSON, bearer token, readable errors."""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request


class CallError(Exception):
    """A failed call with a message fit to show a user."""


def explain_http_error(status: int, detail: str) -> str:
    if status == 400:
        return f"the server rejected the input ({detail})"
    if status == 401:
        return "authentication failed: the token is missing or not valid (use --token or MLTOOL_TOKEN)"
    if status == 403:
        return "forbidden: this token is not allowed to call this endpoint"
    if status == 404:
        return "endpoint not found: check the URL"
    if status >= 500:
        return f"the server failed (HTTP {status}); this is not your input, retry later or report it"
    return f"unexpected HTTP status {status}"


def call_endpoint(url: str, values: list[float], token: str | None = None, timeout: float = 5.0) -> dict:
    """POST {"instances": [values]} to url + '/predict' and return the parsed JSON answer."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url.rstrip("/") + "/predict", data=json.dumps({"instances": [values]}).encode(),
                                     headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("error", "")
        except (ValueError, AttributeError):
            detail = ""
        raise CallError(explain_http_error(e.code, detail)) from None
    except (TimeoutError, socket.timeout):
        raise CallError(f"no answer within {timeout:g} s (see --timeout)") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise CallError(f"no answer within {timeout:g} s (see --timeout)") from None
        raise CallError(f"cannot reach {url}: {e.reason}") from None
    except json.JSONDecodeError:
        raise CallError("the server answered with something that is not JSON") from None
