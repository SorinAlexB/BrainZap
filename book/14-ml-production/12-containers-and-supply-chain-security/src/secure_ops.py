"""Secrets, redaction, scanning, a token-protected model server and a least-privilege check.

Chapter 14.12. Everything uses the standard library. Importing `BearerServer` needs the
`serving` module of chapter 14.6 on the path.
"""
from __future__ import annotations

import hmac
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Mapping


class SecretError(RuntimeError):
    """A required secret is missing. The message names the setting, never a value."""


class Secret:
    """Holds a value that must not leak through printing, logging or formatting."""

    def __init__(self, value: str):
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(****)"

    __str__ = __repr__


def load_secret(name: str, env: Mapping[str, str]) -> Secret:
    """Read secret `name` from the environment, or from the file named by `name_FILE`.

    Fails at start-up with a clear message, so a missing secret is caught at deploy time
    and not by the first customer request.
    """
    if env.get(name):
        return Secret(env[name])
    path = env.get(name + "_FILE")
    if path:
        try:
            with open(path, encoding="utf-8") as f:
                value = f.read().strip()
        except OSError as e:
            raise SecretError(f"{name}_FILE points to a file that cannot be read ({type(e).__name__})") from None
        if value:
            return Secret(value)
    raise SecretError(f"secret {name} is not set (set {name} or {name}_FILE)")


class RedactingFilter(logging.Filter):
    """Replace known secret values and common credential patterns in every log record."""

    PATTERNS = [re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"),
                re.compile(r"(?i)((?:token|password|secret|api_?key)\s*[=:]\s*)\S+")]

    def __init__(self, secrets: list[str] | None = None):
        super().__init__()
        self.secrets = [s for s in (secrets or []) if s]

    def redact(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, "[REDACTED]")
        for pattern in self.PATTERNS:
            text = pattern.sub(r"\1[REDACTED]", text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self.redact(record.getMessage())
        record.args = ()
        return True


# ---------------------------------------------------------------------------
# A secret scanner: patterns plus entropy
# ---------------------------------------------------------------------------


def shannon_entropy(text: str) -> float:
    """Bits per character of the character distribution of `text`."""
    if not text:
        return 0.0
    n = len(text)
    return max(0.0, -sum(c / n * math.log2(c / n) for c in Counter(text).values()))


RULES = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "password_assignment": re.compile(r"(?i)\b(password|passwd|secret|api_?key|token)\b\s*[=:]\s*['\"][^'\"\s]{6,}['\"]"),
}
TOKEN_LIKE = re.compile(r"[A-Za-z0-9+/_=-]{24,}")


def scan_text(text: str, allowlist: set[str] | None = None, entropy_threshold: float = 4.0) -> list[tuple[int, str, str]]:
    """Return (line, rule, shortened excerpt). Lines containing 'allowlist secret' are skipped.

    The entropy rule flags long random-looking strings: it finds secrets no pattern knows, and it
    also flags hashes and other harmless random strings, which is why an allowlist exists.
    """
    allowlist = allowlist or set()
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        if "allowlist secret" in line:
            continue
        hit = False
        for rule, pattern in RULES.items():
            m = pattern.search(line)
            if m and m.group(0) not in allowlist:
                found.append((number, rule, m.group(0)[:6] + "..."))
                hit = True
        if hit:
            continue
        for m in TOKEN_LIKE.finditer(line):
            token = m.group(0)
            if token not in allowlist and shannon_entropy(token) >= entropy_threshold:
                found.append((number, "high_entropy", token[:6] + "..."))
    return found


# ---------------------------------------------------------------------------
# A model server that needs a bearer token
# ---------------------------------------------------------------------------


def make_bearer_server(base_class):
    """Return a subclass of the 14.6 `ModelServer` whose /predict needs `Authorization: Bearer <token>`.

    A request without the header gets 401 and a challenge. A request with a wrong token gets 403.
    /health stays open so the platform's probes work. Tokens are compared in constant time.
    """

    class BearerServer(base_class):
        def __init__(self, *args, token: str, **kwargs):
            self.token = token
            super().__init__(*args, **kwargs)

        def _handler_class(self):
            parent = super()._handler_class()
            server = self

            class Handler(parent):
                def do_POST(self):
                    header = self.headers.get("Authorization")
                    if not header or not header.startswith("Bearer "):
                        body = json.dumps({"error": "authentication required"}).encode()
                        self.send_response(401)
                        self.send_header("WWW-Authenticate", "Bearer")
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    supplied = header[len("Bearer "):].encode()
                    if not hmac.compare_digest(supplied, server.token.encode()):
                        self._send(403, {"error": "token not accepted"})
                        return
                    super().do_POST()

            return Handler

    return BearerServer


# ---------------------------------------------------------------------------
# Least privilege
# ---------------------------------------------------------------------------


def audit_policy(policy: dict, needed: dict[str, set[str]]) -> list[str]:
    """Compare a toy access policy with what a job needs.

    `policy` is {"statements": [{"effect": "allow", "actions": [...], "resources": [...]}]};
    `needed` maps each resource to the set of actions the job actually uses. Returns findings.
    """
    findings = []
    for st in policy["statements"]:
        if st["effect"] != "allow":
            continue
        for res in st["resources"]:
            for act in st["actions"]:
                if act == "*" or act.endswith(":*"):
                    findings.append(f"wildcard action '{act}' on {res}")
                elif res == "*":
                    findings.append(f"action '{act}' allowed on every resource")
                elif act not in needed.get(res, set()):
                    findings.append(f"'{act}' on {res} is never used")
            if res == "*" and any(a == "*" for a in st["actions"]):
                findings.append("allow everything on everything")
    return sorted(set(findings))
