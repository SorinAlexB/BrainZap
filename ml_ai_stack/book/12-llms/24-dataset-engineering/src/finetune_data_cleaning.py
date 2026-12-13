"""Cleaning and filtering text for fine-tuning data (chapter 12.24, Step 4)."""
from __future__ import annotations

import html
import random
import re
import sys
from collections import Counter
from pathlib import Path

_GUARD = Path(__file__).resolve().parents[3] / "13-llm-and-agent-engineering" / "12-guardrails" / "src"
if str(_GUARD) not in sys.path:
    sys.path.append(str(_GUARD))
from guardrails import mask_pii  # noqa: E402,F401  (chapter 13.12: emails, phone numbers and Luhn-valid card numbers)

TAG = re.compile(r"<[^>]+>")
MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
MD_MARK = re.compile(r"^\s{0,3}(#{1,6}\s+|[-*]\s+|>\s+)", re.MULTILINE)


def strip_markup(text: str) -> str:
    """Remove HTML tags and entities and common Markdown marks, keep the words, and collapse whitespace."""
    text = html.unescape(TAG.sub(" ", text))
    text = MD_LINK.sub(r"\1", text)
    text = MD_MARK.sub("", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def quality_signals(text: str) -> dict[str, float]:
    """Cheap signals of whether a text is natural prose: length, share of letters, the most frequent word's share,
    the longest run of one character, and the share of repeated word trigrams."""
    words = text.split()
    n = len(words)
    letters = sum(c.isalpha() for c in text)
    counts = Counter(w.lower() for w in words)
    longest = max((len(m.group(0)) for m in re.finditer(r"(.)\1*", text)), default=0)
    grams = [tuple(words[i:i + 3]) for i in range(max(n - 2, 0))]
    return {"words": float(n), "alpha_share": letters / max(len(text), 1),
            "top_word_share": (counts.most_common(1)[0][1] / n) if n else 1.0, "longest_run": float(longest),
            "repeat_share": 1.0 - len(set(grams)) / len(grams) if grams else 0.0}


def passes_filter(text: str, min_words: int = 5, max_words: int = 400, min_alpha: float = 0.6,
                  max_top_word: float = 0.25, max_run: int = 8, max_repeat: float = 0.3) -> bool:
    s = quality_signals(text)
    return (min_words <= s["words"] <= max_words and s["alpha_share"] >= min_alpha
            and s["top_word_share"] <= max_top_word and s["longest_run"] <= max_run
            and s["repeat_share"] <= max_repeat)


GOOD = ["the model reads the question and writes a short answer", "to reset the router unplug it for ten seconds",
        "a tokenizer splits text into pieces that the model can embed", "she walked to the market and bought three apples",
        "the report explains why revenue fell in the second quarter", "you can sort a list in python with the sorted function"]


def make_mixed_texts(n: int = 200, seed: int = 0, junk_share: float = 0.3) -> list[tuple[str, bool]]:
    """(text, is_good) pairs. Good texts are short English sentences wrapped in HTML or Markdown noise; junk is
    keyword repetition, symbol soup, repeated characters or a one-word fragment."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if rng.random() < junk_share:
            kind = rng.choice(["keywords", "symbols", "run", "fragment"])
            text = {"keywords": " ".join(["buy cheap watches online"] * rng.randint(3, 6)),
                    "symbols": "".join(rng.choice("#$%^&*~|=+<>") for _ in range(40)) + " 1234",
                    "run": "wow " + "o" * 30 + " nice",
                    "fragment": "click here"}[kind]
            out.append((text, False))
        else:
            s = rng.choice(GOOD)
            wrap = rng.choice(["<p>{}</p>", "<div class='x'>{} &amp; more</div>", "## {}", "**{}**", "{}"])
            out.append((wrap.format(s), True))
    return out


def select_top(items: list, scores: list[float], fraction: float) -> list:
    """The `fraction` of items with the highest score (ties broken by position)."""
    k = max(1, round(fraction * len(items)))
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    return [items[i] for i in order[:k]]
