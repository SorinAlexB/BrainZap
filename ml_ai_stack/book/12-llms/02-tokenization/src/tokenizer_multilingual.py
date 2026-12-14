"""Token cost of the same sentence in different scripts (chapter 12.2, Step 8)."""
from __future__ import annotations

# One short sentence, "The weather is nice today", in several languages.
PARALLEL = {
    "English": "The weather is nice today.",
    "German": "Das Wetter ist heute schön.",
    "French": "Il fait beau aujourd'hui.",
    "Russian": "Сегодня хорошая погода.",
    "Chinese": "今天天气很好。",
    "Japanese": "今日は天気がいいです。",
    "Arabic": "الطقس جميل اليوم.",
    "Hindi": "आज मौसम अच्छा है।",
}
# Scripts written without spaces between words have no meaningful "words" to count.
UNSPACED = {"Chinese", "Japanese"}


def tokens_per_char(n_tokens: int, text: str) -> float:
    """Tokens divided by Unicode characters."""
    return n_tokens / len(text)


def tokens_per_word(n_tokens: int, text: str) -> float | None:
    """Tokens divided by whitespace-separated words; None when words are not delimited."""
    words = len(text.split())
    return n_tokens / words if words > 1 else None


def token_ratio(n_tokens: int, n_reference: int) -> float:
    """How many times more tokens than the reference-language version of the same content."""
    return n_tokens / n_reference


def cost_multiplier(n_tokens: int, n_reference: int) -> float:
    """Price multiplier for the same content, when price is per token: equal to the token ratio."""
    return token_ratio(n_tokens, n_reference)


def latency_multiplier(n_tokens: int, n_reference: int, prefill_share: float = 0.0) -> float:
    """Generation time multiplier when time is proportional to output tokens.

    `prefill_share` is the fraction of the reference time that does not scale with token count
    (network, queueing); it dilutes the multiplier toward 1.
    """
    return prefill_share + (1.0 - prefill_share) * token_ratio(n_tokens, n_reference)
