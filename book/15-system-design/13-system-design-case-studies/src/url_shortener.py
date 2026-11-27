"""A URL shortener: base62 codes, two ways to mint them, and the sizing maths."""
from __future__ import annotations

import hashlib

import numpy as np

ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
BASE = len(ALPHABET)  # 62
_INDEX = {c: i for i, c in enumerate(ALPHABET)}


def base62_encode(n: int) -> str:
    """Write a non-negative integer in base 62 with the digits of ALPHABET."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return ALPHABET[0]
    digits = []
    while n > 0:
        n, r = divmod(n, BASE)
        digits.append(ALPHABET[r])
    return "".join(reversed(digits))


def base62_decode(s: str) -> int:
    """Inverse of base62_encode."""
    n = 0
    for c in s:
        n = n * BASE + _INDEX[c]
    return n


class CounterShortener:
    """Mint codes from a global counter: unique by construction, but guessable.

    `start` lets every code have the same length: start at 62**6 and the first
    62**7 - 62**6 codes all have exactly 7 characters.
    """

    def __init__(self, start: int = 0):
        self.next_id = start
        self.code_to_url: dict[str, str] = {}
        self.url_to_code: dict[str, str] = {}

    def shorten(self, url: str) -> str:
        if url in self.url_to_code:          # same long URL -> same short code
            return self.url_to_code[url]
        code = base62_encode(self.next_id)
        self.next_id += 1
        self.code_to_url[code] = url
        self.url_to_code[url] = code
        return code

    def resolve(self, code: str) -> str | None:
        return self.code_to_url.get(code)


class HashShortener:
    """Mint codes from a hash of the URL, truncated to `length` characters.

    Two different URLs can get the same truncated hash. On a collision we
    re-hash with a counter appended and try again, so every stored code is unique.
    """

    def __init__(self, length: int = 7):
        self.length = length
        self.code_to_url: dict[str, str] = {}
        self.collisions = 0

    def _candidate(self, url: str, attempt: int) -> str:
        digest = hashlib.sha256(f"{url}#{attempt}".encode()).digest()
        code = base62_encode(int.from_bytes(digest[:8], "big"))
        return code.rjust(self.length, ALPHABET[0])[-self.length:]

    def shorten(self, url: str) -> str:
        attempt = 0
        while True:
            code = self._candidate(url, attempt)
            owner = self.code_to_url.get(code)
            if owner is None:
                self.code_to_url[code] = url
                return code
            if owner == url:
                return code
            self.collisions += 1
            attempt += 1

    def resolve(self, code: str) -> str | None:
        return self.code_to_url.get(code)


def collision_probability(n: int, space: int) -> float:
    """Probability that n uniformly random codes from `space` values are not all distinct.

    Exact birthday-problem formula: 1 - prod_{i<n} (1 - i/space).
    """
    if n > space:
        return 1.0
    i = np.arange(n, dtype=np.float64)
    return float(-np.expm1(np.log1p(-i / space).sum()))


def shortener_estimate(new_per_day: float, read_write_ratio: float, years: float,
                       bytes_per_record: float) -> dict[str, float]:
    """Back-of-the-envelope load and storage for a URL shortener."""
    seconds_per_day = 86_400
    writes_per_s = new_per_day / seconds_per_day
    records = new_per_day * 365 * years
    return {
        "writes_per_s": writes_per_s,
        "reads_per_s": writes_per_s * read_write_ratio,
        "records": records,
        "storage_tb": records * bytes_per_record / 1e12,
    }
