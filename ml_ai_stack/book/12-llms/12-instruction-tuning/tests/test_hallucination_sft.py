import copy

import pytest
import torch

from hallucination_sft import (IDK, code_of, make_fact_world, outcome_rates, sft, sft_set, snowball_rates,
                               train_base, two_step_set)
from sft import SFTTokenizer

torch.set_num_threads(1)
TOK = SFTTokenizer()
WORLD = make_fact_world(20, seed=0)


@pytest.fixture(scope="module")
def base():
    return train_base(TOK, WORLD, steps=300)


def test_world_splits_are_disjoint_and_sized():
    ks, us, hs = set(WORLD.known), set(WORLD.unknown), set(WORLD.held_out)
    assert len(ks) == len(us) == len(hs) == 20 and not (ks & us or ks & hs or us & hs)


def test_sft_sets():
    force, abstain = sft_set(WORLD, "force"), sft_set(WORLD, "abstain")
    assert len(force) == len(abstain) == 40
    assert all(e.output == IDK for e in abstain[20:]) and all(e.output in "abcdefgh" for e in force)
    with pytest.raises(ValueError):
        sft_set(WORLD, "other")


def test_code_of_is_a_permutation():
    assert sorted(code_of(c) for c in "abcdefgh") == list("abcdefgh") and code_of("a") == "d" and code_of("f") == "a"


def test_forced_answers_hallucinate_more_than_abstaining_ones(base):
    forced = sft(copy.deepcopy(base), TOK, sft_set(WORLD, "force"), steps=150)
    abstain = sft(copy.deepcopy(base), TOK, sft_set(WORLD, "abstain"), steps=150)
    f, a = outcome_rates(forced, TOK, WORLD.held_out), outcome_rates(abstain, TOK, WORLD.held_out)
    assert f["idk"] == 0 and f["confident_wrong"] > 0.5
    assert a["confident_wrong"] < f["confident_wrong"] - 0.2
    assert outcome_rates(abstain, TOK, WORLD.unknown)["idk"] > 0.9  # it learned what it was taught


def test_snowballing_after_wrong_first_token(base):
    m = sft(copy.deepcopy(base), TOK, two_step_set({**WORLD.known, **WORLD.unknown}), steps=150)
    r = snowball_rates(m, TOK, WORLD.known)
    assert r["second_correct_clean"] > 0.9
    assert r["second_follows_wrong_prefix"] > 0.7 and r["second_correct_after_injection"] < 0.2
