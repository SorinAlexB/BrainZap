import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "06-model-serving" / "src"))
from secure_ops import (RedactingFilter, Secret, SecretError, audit_policy, load_secret, make_bearer_server,
                        scan_text, shannon_entropy)
from serving import ModelServer


def test_load_secret_env_file_and_failure(tmp_path):
    assert load_secret("T", {"T": "abc"}).reveal() == "abc"
    f = tmp_path / "t"
    f.write_text("from-file\n")
    assert load_secret("T", {"T_FILE": str(f)}).reveal() == "from-file"
    with pytest.raises(SecretError, match="T is not set"):
        load_secret("T", {})
    with pytest.raises(SecretError, match="cannot be read"):
        load_secret("T", {"T_FILE": str(tmp_path / "missing")})


def test_secret_never_prints():
    s = Secret("hunter22")
    assert "hunter22" not in repr(s) and "hunter22" not in f"{s}" and "hunter22" not in str([s])


def test_redacting_filter_in_logging():
    logger = logging.getLogger("t_redact")
    logger.handlers.clear()
    records = []

    class H(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = H()
    h.addFilter(RedactingFilter(["s3cr3tvalue"]))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)
    logger.info("connecting with %s", "s3cr3tvalue")
    logger.info("header Authorization: Bearer abc.def.ghi")
    logger.info("password=hunter22 ok")
    assert all("s3cr3tvalue" not in m and "abc.def" not in m and "hunter22" not in m for m in records)
    assert records[2].endswith("[REDACTED] ok")


def test_entropy_orders_text():
    assert shannon_entropy("aaaaaaaa") == 0
    assert shannon_entropy("abcdefgh") == 3.0
    assert shannon_entropy("") == 0


def test_scanner_rules_allowlist_and_false_positive():
    text = 'key = "AKIAABCDEFGHIJKLMNOP"\nname = "hello"\nx = "q8Zr3Lw0Vb7Nc1XyT5pKd9Mh2Gs6Fa4J"\n'
    rules = [r for _, r, _ in scan_text(text)]
    assert rules == ["aws_access_key", "high_entropy"]
    allowed = text.replace('"q8Zr3Lw0Vb7Nc1XyT5pKd9Mh2Gs6Fa4J"', '"q8Zr3Lw0Vb7Nc1XyT5pKd9Mh2Gs6Fa4J"  # allowlist secret')
    assert [r for _, r, _ in scan_text(allowed)] == ["aws_access_key"]
    assert scan_text("sha = " + "a" * 40) == []          # low entropy: not flagged


def test_scanner_private_key_and_password():
    found = scan_text("-----BEGIN RSA PRIVATE KEY-----\npassword = 'abcdef123'\n")
    assert [r for _, r, _ in found] == ["private_key", "password_assignment"]


def _call(url, token=None, path="/predict", body=b'{"instances": [[1.0]]}'):
    req = urllib.request.Request(url + path, data=body if path == "/predict" else None,
                                 headers={"Content-Type": "application/json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def test_bearer_server_status_codes():
    server = make_bearer_server(ModelServer)(lambda X: X[:, 0] + 1, 1, {"version": "t"}, token="good").start()
    try:
        assert _call(server.url, None)[0] == 401
        assert _call(server.url, None)[2].get("WWW-Authenticate") == "Bearer"
        assert _call(server.url, "bad")[0] == 403
        code, body, _ = _call(server.url, "good")
        assert code == 200 and body["predictions"] == [2.0]
        assert _call(server.url, None, "/health")[0] == 200
    finally:
        server.stop()


def test_audit_policy():
    policy = {"statements": [
        {"effect": "allow", "actions": ["storage:read"], "resources": ["bucket/models"]},
        {"effect": "allow", "actions": ["storage:*"], "resources": ["bucket/data"]},
        {"effect": "allow", "actions": ["storage:write"], "resources": ["bucket/models"]},
        {"effect": "allow", "actions": ["logs:write"], "resources": ["*"]},
    ]}
    needed = {"bucket/models": {"storage:read"}, "bucket/data": {"storage:read"}}
    assert audit_policy(policy, needed) == [
        "'storage:write' on bucket/models is never used",
        "action 'logs:write' allowed on every resource",
        "wildcard action 'storage:*' on bucket/data"]
