"""Tests for chapter 13.21: content parts, image and video budgets, WER, voice delay and the solutions."""
import sys
from math import ceil
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from multimodal_app import (VoiceStages, area_tokens, fit_within, response_delay, tile_tokens,  # noqa: E402
                            user_message, video_frame_times, word_error_rate)
from multimodal_app_solutions import (batch_image_cost, frames_within_budget, normalize_transcript,  # noqa: E402
                                  normalized_wer, speakable_chunks)


def test_user_message_orders_parts():
    m = user_message("q", images=["a", "b"], audio="clip")
    assert [p["type"] for p in m["content"]] == ["image", "image", "audio", "text"]
    assert user_message("only text")["content"] == [{"type": "text", "text": "only text"}]


def test_fit_within_and_token_schemes():
    assert fit_within(100, 50, 1568) == (100, 50)
    assert fit_within(3136, 1000, 1568) == (1568, 500)
    with pytest.raises(ValueError):
        fit_within(0, 10, 100)
    assert area_tokens(750, 1) == 1 and area_tokens(1000, 1000) == ceil(1_000_000 / 750)
    assert tile_tokens(512, 512) == 85 + 170
    assert tile_tokens(4032, 3024) == 85 + 170 * 4          # 1024 x 768 after resizing
    assert tile_tokens(1920, 1080) == 85 + 170 * 6
    assert area_tokens(960, 540) < area_tokens(1920, 1080)


def test_video_frame_times():
    assert video_frame_times(4, 1, 10) == [0, 1, 2, 3, 4]
    t = video_frame_times(100, 1, 4)
    assert t == [12.5, 37.5, 62.5, 87.5]
    with pytest.raises(ValueError):
        video_frame_times(0, 1, 1)


def test_word_error_rate_cases():
    assert word_error_rate("a b c", "a b c") == 0
    assert word_error_rate("a b c", "a x c") == pytest.approx(1 / 3)
    assert word_error_rate("a b c", "a c") == pytest.approx(1 / 3)
    assert word_error_rate("a", "x y z") == 3.0                 # can exceed 1
    with pytest.raises(ValueError):
        word_error_rate("", "a")


def test_voice_delay_streaming_is_sum_of_first_chunks():
    s = VoiceStages(500, 150, 350, 2400, 200, 1800)
    assert response_delay(s, streaming=True) == 1200
    assert response_delay(s, streaming=False) == 4850


def test_batch_image_cost():
    full = batch_image_cost([(1920, 1080)] * 10_000, 3.0)
    half = batch_image_cost([(960, 540)] * 10_000, 3.0)
    assert full == pytest.approx(1844 * 10_000 * 3 / 1e6)
    assert half < full / 2


def test_normalization_and_wer():
    assert normalize_transcript("Please transfer two hundred euros.") == "please transfer 200 euros"
    assert normalize_transcript("twenty five, ok") == "25 ok"
    assert normalized_wer("Please transfer two hundred euros.", "please transfer 200 euros") == 0
    assert normalized_wer("send it now", "send it later") == pytest.approx(1 / 3)


def test_frames_within_budget():
    assert frames_within_budget(180, 300, 20_000) == 5          # 37 frames = 11,100 tokens; 2 s needs 27,300
    assert frames_within_budget(180, 300, 1_000) is None
    assert frames_within_budget(10, 10, 10_000) == 0.5


def test_speakable_chunks():
    toks = ["Sure", ",", " your", " order", " 42", " ships", " today", ".", " It", " arrives", " on",
            " Friday", ",", " before", " noon", "."]
    assert speakable_chunks(toks, min_chars=20) == ["Sure, your order 42 ships today.", "It arrives on Friday,", "before noon."]
    assert speakable_chunks(toks, min_chars=1)[0] == "Sure,"
    assert speakable_chunks(["no end"]) == ["no end"]
