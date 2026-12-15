"""Solutions to the exercises of chapter 13.21."""
from __future__ import annotations

import re

from multimodal_app import area_tokens, video_frame_times, word_error_rate

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30,
          "forty": 40, "fifty": 50}


def batch_image_cost(sizes: list[tuple[int, int]], price_in_per_mtok: float, max_edge: int = 1568) -> float:
    """Dollar cost of the image tokens for a batch of images under the area scheme."""
    return sum(area_tokens(w, h, max_edge) for w, h in sizes) * price_in_per_mtok / 1_000_000


def normalize_transcript(text: str) -> str:
    """Lower-case, drop punctuation, and turn simple spelled numbers into digits
    ('two hundred' -> '200', 'twenty five' -> '25'), so formatting is not scored as error."""
    words = re.sub(r"[^\w\s']", " ", text.lower()).split()
    out: list[str] = []
    i = 0
    while i < len(words):
        w = words[i]
        if w in _UNITS:
            value = _UNITS[w]
            j = i + 1
            if value >= 20 and j < len(words) and words[j] in _UNITS and _UNITS[words[j]] < 10:
                value += _UNITS[words[j]]
                j += 1
            if j < len(words) and words[j] == "hundred":
                value *= 100
                j += 1
            out.append(str(value))
            i = j
        else:
            out.append(w)
            i += 1
    return " ".join(out)


def normalized_wer(reference: str, hypothesis: str) -> float:
    return word_error_rate(normalize_transcript(reference), normalize_transcript(hypothesis))


def frames_within_budget(duration_s: float, tokens_per_frame: int, budget: int,
                         candidates: tuple[float, ...] = (0.5, 1, 2, 5, 10, 30)) -> float | None:
    """The densest sampling interval (smallest seconds between frames) whose frame
    count fits the token budget without needing the max_frames cap, or None."""
    for every in sorted(candidates):
        n = len(video_frame_times(duration_s, every, max_frames=10**9))
        if n * tokens_per_frame <= budget:
            return every
    return None


def speakable_chunks(tokens: list[str], min_chars: int = 20) -> list[str]:
    """Group a stream of LLM text tokens into chunks to send to text-to-speech: cut
    after a sentence end (. ! ?) or, once the chunk is long enough, after a comma or
    semicolon. Whatever is left at the end is flushed as the last chunk."""
    chunks, buf = [], ""
    for tok in tokens:
        buf += tok
        stripped = buf.rstrip()
        if stripped.endswith((".", "!", "?")) or (len(stripped) >= min_chars and stripped.endswith((",", ";"))):
            chunks.append(stripped.strip())
            buf = ""
    if buf.strip():
        chunks.append(buf.strip())
    return chunks
