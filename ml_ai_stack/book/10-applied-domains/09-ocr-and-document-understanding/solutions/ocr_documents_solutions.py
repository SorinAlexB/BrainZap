"""Solutions to the exercises of chapter 10.9."""
from __future__ import annotations

import itertools
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ocr_documents import edit_distance  # noqa: E402


def cer_by_hand() -> tuple[int, float]:
    """'40371' -> '4O3711': substitute 0 by O, then insert a final 1: distance 2. CER = 2 / 5 = 0.4."""
    return 2, 2 / 5


def collapse(path, blank="-") -> str:
    out, prev = [], None
    for c in path:
        if c != prev and c != blank:
            out.append(c)
        prev = c
    return "".join(out)


def paths_to_ab() -> list[str]:
    """Five paths: 'aab', 'abb', '-ab', 'a-b', 'ab-'."""
    return sorted("".join(p) for p in itertools.product("ab-", repeat=3) if collapse(p) == "ab")


def min_frames(label) -> int:
    """U frames for the characters plus one blank between every pair of equal neighbours: without a blank,
    'aa' on consecutive frames collapses to a single 'a'."""
    return len(label) + sum(1 for a, b in zip(label, label[1:]) if a == b)


def brute_min_frames(label, alphabet="ab", max_T: int = 7) -> int:
    for T in range(1, max_T + 1):
        if any(collapse(p) == "".join(label) for p in itertools.product(alphabet + "-", repeat=T)):
            return T
    return -1


def extract_fields_below(tokens: list[dict], keys: dict[str, str], x_tol: int = 15) -> dict[str, str | None]:
    """Right of the key on the same line first; otherwise the nearest token below whose left edge is within x_tol.
    Tokens that are themselves keys are never taken as values, so 'Name ... Date' on one line does not
    make 'Date' the name."""
    is_key = lambda t: any(re.fullmatch(p, t["text"], flags=re.I) for p in keys.values())
    tokens_v = [t for t in tokens if not is_key(t)]
    out = {}
    for field, pattern in keys.items():
        key = next((t for t in tokens if re.fullmatch(pattern, t["text"], flags=re.I)), None)
        if key is None:
            out[field] = None
            continue
        right = [t for t in tokens_v if abs(t["y"] - key["y"]) <= 4 and t["x"] > key["x"]]
        if right:
            out[field] = min(right, key=lambda t: t["x"])["text"]
            continue
        below = [t for t in tokens_v if t["y"] > key["y"] + 4 and abs(t["x"] - key["x"]) <= x_tol]
        out[field] = min(below, key=lambda t: t["y"])["text"] if below else None
    return out


def parse_amount(text: str) -> float:
    return float(text.replace("O", "0").replace("o", "0").replace(",", "."))


def check_receipt(fields: dict[str, str]) -> bool:
    """True if subtotal + tax = total within a cent.

    It catches a misread digit in any one of the three amounts (the sum stops matching), which is the most
    common costly OCR error on receipts. It cannot catch an error that keeps the sum consistent, such as the
    same wrong digit in the subtotal and the total, or a field read from the wrong line that happens to fit.
    """
    try:
        sub, tax, tot = (parse_amount(fields[k]) for k in ("subtotal", "tax", "total"))
    except (KeyError, ValueError, TypeError):
        return False
    return abs(sub + tax - tot) < 0.005
