"""Engineering helpers for multimodal LLM applications: content parts, image and video
token budgets, word error rate for speech, and the latency budget of a voice agent.

Token formulas follow two schemes providers have published (an area-based one and a
tile-based one). Providers change them; check the current documentation before you
rely on the exact numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil


# ---------------------------------------------------------------- content parts
def user_message(text: str, images: list[str] | None = None, audio: str | None = None) -> dict:
    """One user turn made of typed parts. `images` and `audio` are references (a URL,
    a file id or base64 data); the model sees them in the order given, then the text."""
    parts: list[dict] = [{"type": "image", "source": ref} for ref in images or []]
    if audio:
        parts.append({"type": "audio", "source": audio})
    parts.append({"type": "text", "text": text})
    return {"role": "user", "content": parts}


# ---------------------------------------------------------------- image tokens
def fit_within(width: int, height: int, max_edge: int) -> tuple[int, int]:
    """Shrink (never enlarge) so that the longer edge is at most max_edge, keeping the aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError("image sides must be positive")
    scale = min(1.0, max_edge / max(width, height))
    return max(1, int(width * scale)), max(1, int(height * scale))


def area_tokens(width: int, height: int, max_edge: int = 1568, pixels_per_token: int = 750) -> int:
    """Area-based scheme: resize so the long edge fits, then about one token per
    `pixels_per_token` pixels (Anthropic has documented this scheme)."""
    w, h = fit_within(width, height, max_edge)
    return ceil(w * h / pixels_per_token)


def tile_tokens(width: int, height: int, base: int = 85, per_tile: int = 170, tile: int = 512) -> int:
    """Tile-based scheme: fit in 2048 x 2048, scale so the short side is at most 768,
    then a base cost plus a cost per 512-pixel tile (OpenAI has documented this
    scheme for high-detail images)."""
    w, h = fit_within(width, height, 2048)
    short = min(w, h)
    if short > 768:
        w, h = int(w * 768 / short), int(h * 768 / short)
    return base + per_tile * ceil(w / tile) * ceil(h / tile)


def video_frame_times(duration_s: float, every_s: float, max_frames: int) -> list[float]:
    """Timestamps of the frames to send for a video: one every `every_s` seconds,
    spread evenly over the clip if that would exceed `max_frames`."""
    if duration_s <= 0 or every_s <= 0 or max_frames <= 0:
        raise ValueError("duration, interval and max_frames must be positive")
    n = int(duration_s // every_s) + 1
    if n <= max_frames:
        return [round(i * every_s, 3) for i in range(n)]
    step = duration_s / max_frames
    return [round(step * (i + 0.5), 3) for i in range(max_frames)]


# ---------------------------------------------------------------- speech quality
def word_error_rate(reference: str, hypothesis: str) -> float:
    """(substitutions + deletions + insertions) / words in the reference, from the
    word-level edit distance. Can exceed 1 when the hypothesis adds many words."""
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        raise ValueError("the reference must contain at least one word")
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


# ---------------------------------------------------------------- voice agents
@dataclass
class VoiceStages:
    """Milliseconds spent by each stage of a cascaded voice agent (speech to text,
    LLM, text to speech) for one user turn."""
    end_of_turn_ms: int        # silence the voice-activity detector waits before deciding the user is done
    stt_final_ms: int          # time from end of speech to the final transcript
    llm_first_token_ms: int    # time to first token
    llm_total_ms: int          # time to the whole answer
    tts_first_audio_ms: int    # time from the first text chunk to the first audio
    tts_total_ms: int          # time to synthesise the whole answer


def response_delay(s: VoiceStages, streaming: bool) -> int:
    """Silence the user hears between finishing a sentence and hearing the agent.

    Without streaming, each stage waits for the previous one to finish completely.
    With streaming, speech synthesis starts on the first chunk of LLM text.
    """
    if streaming:
        return s.end_of_turn_ms + s.stt_final_ms + s.llm_first_token_ms + s.tts_first_audio_ms
    return s.end_of_turn_ms + s.stt_final_ms + s.llm_total_ms + s.tts_total_ms
