"""A model server that requires a bearer token, for trying the client (needs chapter 14.6's `serving` module).

Minimal on purpose: a missing or wrong token gets 401. Chapter 14.12 builds the careful version.
"""
from __future__ import annotations

import hmac

from serving import ModelServer


class TokenModelServer(ModelServer):
    """ModelServer whose /predict needs `Authorization: Bearer <token>`; /health and /metadata stay open."""

    def __init__(self, *args, token: str, **kwargs):
        self.token = token
        super().__init__(*args, **kwargs)

    def _handler_class(self):
        base = super()._handler_class()
        server = self

        class Handler(base):
            def do_POST(self):
                header = self.headers.get("Authorization", "")
                supplied = header[len("Bearer "):] if header.startswith("Bearer ") else ""
                if not hmac.compare_digest(supplied.encode(), server.token.encode()):
                    self._send(401, {"error": "missing or invalid token"})
                    return
                super().do_POST()

        return Handler
