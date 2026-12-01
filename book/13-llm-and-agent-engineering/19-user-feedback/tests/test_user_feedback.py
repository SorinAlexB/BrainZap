import random

import numpy as np
import pytest

from user_feedback import (COMPLAINTS, CORRECTIONS, PRAISE, Conversation, SentimentClassifier, ask_strategies, auroc,
                           combine_signals, complaint_type, count_corrections, length_bias_fit, make_conversations,
                           make_preference_pairs, mean_rating_vs_truth, side_by_side, signal_table, star_rating, stopped_early)

CONVS = make_conversations(3000)
CLF = SentimentClassifier()


def test_extractors_on_hand_cases():
    assert count_corrections(["Show me the invoice.", "No, I meant the second one.", "That's not what I asked."]) == 2
    assert count_corrections(["Nobody called me.", "Not bad"]) == 0
    assert complaint_type("This is WRONG, the date differs") == "wrong" and complaint_type("You keep repeating yourself") == "repetition"
    assert complaint_type("Too long, just give me the answer") == "length" and complaint_type("What is the refund window?") is None
    assert all(complaint_type(v) == k for k, v in COMPLAINTS.items())
    assert stopped_early(Conversation(0.3, ["Show me the invoice."])) and not stopped_early(Conversation(0.9, ["Thanks a lot, great"]))
    assert not stopped_early(Conversation(0.9, ["a", "b"]))


def test_sentiment_separates_praise_from_complaints():
    assert min(CLF.positive(m) for m in PRAISE) > 0.5 > max(CLF.positive(m) for m in CORRECTIONS)
    assert CLF.positive("This is useless") < 0.5 < CLF.positive("Thanks, very helpful")


def test_thumbs_are_sparse_and_biased_while_implicit_signals_are_dense():
    table = signal_table(CONVS, CLF)
    assert table["thumbs"]["coverage"] < 0.06 and table["turns"]["coverage"] == 1.0 and table["regenerations"]["coverage"] > 0.3
    thumbed = [c for c in CONVS if c.thumbs]
    assert np.mean([c.quality for c in thumbed]) < np.mean([c.quality for c in CONVS]) - 0.05          # biased toward unhappy users
    assert table["regenerations"]["corr_with_quality"] < -0.25 and table["stopped_early"]["corr_with_quality"] < -0.1
    assert table["last_sentiment"]["corr_with_quality"] > 0.15 and abs(table["thumbs"]["corr_with_quality"]) < 0.2


def test_combining_signals_beats_every_single_one():
    res = combine_signals(CONVS[:1500], CONVS[1500:], CLF)
    singles = {k: v for k, v in res.items() if k != "combined"}
    assert res["combined"] > max(singles.values()) + 0.03 and res["combined"] > 0.7
    assert auroc(np.array([0.9, 0.1]), np.array([1, 0])) == 1.0


def test_preference_pair_format():
    pairs = make_preference_pairs(CONVS)
    assert pairs and all(set(p) == {"prompt", "chosen", "rejected"} and p["chosen"] != p["rejected"] for p in pairs)
    assert len(pairs) == sum(1 for c in CONVS if (c.regenerations or c.edited))
    keep = Conversation(0.9, ["x"], regenerations=0, edited=False, first_response="a", final_response="a", prompt="p")
    assert make_preference_pairs([keep]) == []


def test_asking_after_failure_hears_more_per_prompt_and_annoys_fewer_happy_users():
    r = ask_strategies(CONVS)
    assert r["after detected failure"]["heard_per_100_prompts"] > 5 * r["at start"]["heard_per_100_prompts"]
    assert r["after detected failure"]["annoyed_share"] < r["at start"]["annoyed_share"] / 2
    assert r["at start"]["prompts"] == pytest.approx(1000) and r["when confidence is low"]["prompts"] < 400


def test_leniency_inflates_ratings_and_randomising_sides_removes_position_bias():
    honest, truth, top0 = mean_rating_vs_truth(CONVS, 0.0)
    lenient, _, top8 = mean_rating_vs_truth(CONVS, 0.8)
    assert honest == pytest.approx(truth, abs=0.1) and lenient > honest + 0.5 and top8 > 2 * top0
    assert 1 <= star_rating(0.0, random.Random(0)) <= 5
    fixed = side_by_side(0.5, 6000, 0.1, randomise=False)
    rand = side_by_side(0.5, 6000, 0.1, randomise=True)
    assert abs(fixed - 0.5) > 0.07 and abs(rand - 0.5) < 0.03
    assert side_by_side(0.6, 6000, 0.1, True) == pytest.approx(0.6, abs=0.03)


def test_length_bias_shows_up_as_a_coefficient():
    r = length_bias_fit()
    assert r["length_coef"] == pytest.approx(1.2, abs=0.2) and r["quality_coef"] == pytest.approx(1.2, abs=0.2)
    assert r["longer_wins_when_equal_quality"] > 0.55
    assert length_bias_fit(length_effect=0.0)["length_coef"] == pytest.approx(0.0, abs=0.15)
