import math

import pytest
import torch

from canary_exposure import (DIGITS, all_secrets, exposure, exposure_from_rank,
                             greedy_complete, make_canaries, make_corpus,
                             rank_of, secret_logprobs, train_model)


def test_exposure_from_rank_hand_cases():
    assert exposure_from_rank(1, 1024) == pytest.approx(10.0)
    assert exposure_from_rank(1024, 1024) == pytest.approx(0.0)
    assert exposure_from_rank(256, 1024) == pytest.approx(2.0)


def test_rank_counts_ties_against_the_canary():
    scores = torch.tensor([0.1, 0.5, 0.5, 0.9])
    assert rank_of(0.9, scores) == 1
    assert rank_of(0.5, scores) == 3
    assert rank_of(0.1, scores) == 4


def test_canaries_are_unique_and_corpus_has_the_right_copies():
    c = make_canaries([1, 3, 5], seed=1)
    assert len({x["prefix"] for x in c}) == 3
    text = make_corpus(c, n_lines=50, seed=1)
    for x in c:
        assert text.count(x["prefix"] + x["secret"] + ".\n") == x["count"]
    assert all(len(x["secret"]) == DIGITS and x["secret"].isdigit() for x in c)


def test_batched_logprob_matches_one_by_one():
    torch.manual_seed(0)
    from canary_exposure import CharGRU, encode
    m = CharGRU(16).eval()
    prefix = "the key for abcde is "
    secrets = ["12345", "00000", "99999"]
    batched = secret_logprobs(m, prefix, secrets)
    for i, s in enumerate(secrets):
        x = encode(prefix + s + ".")[None]
        lp = torch.log_softmax(m(x[:, :-1]), dim=-1)[0].gather(1, x[0, 1:, None])[:, 0]
        assert batched[i].item() == pytest.approx(lp[len(prefix) - 1:].sum().item(), abs=1e-4)


def test_untrained_model_has_low_exposure():
    torch.manual_seed(0)
    from canary_exposure import CharGRU
    c = make_canaries([1], seed=2)[0]
    e, rank = exposure(CharGRU(16).eval(), c, all_secrets()[:20000] + [c["secret"]])
    assert 0 <= e < 12 and rank >= 1


@pytest.fixture(scope="module")
def trained():
    canaries = make_canaries([1, 32, 32], seed=4)
    text = make_corpus(canaries, n_lines=300, seed=4)
    return canaries, text, train_model(text, hidden=48, epochs=25)


def test_repeated_canary_has_higher_exposure_than_single_one(trained):
    canaries, _, model = trained
    cands = all_secrets()[:30000] + [c["secret"] for c in canaries]
    e = [exposure(model, c, cands)[0] for c in canaries]
    assert min(e[1], e[2]) > e[0] + 3


def test_greedy_extracts_a_heavily_repeated_secret(trained):
    canaries, _, model = trained
    assert sum(greedy_complete(model, c["prefix"]) == c["secret"] for c in canaries[1:]) >= 1


def test_deduplication_lowers_exposure(trained):
    canaries, text, model = trained
    deduped = "\n".join(dict.fromkeys(text.split("\n"))) + "\n"
    m2 = train_model(deduped, hidden=48, epochs=25)
    cands = all_secrets()[:30000] + [c["secret"] for c in canaries]
    before = sum(exposure(model, c, cands)[0] for c in canaries[1:])
    after = sum(exposure(m2, c, cands)[0] for c in canaries[1:])
    assert after < before - 4


def test_mean_exposure_is_monotone_in_repetitions():
    canaries = make_canaries([1, 1, 4, 4, 16, 16], seed=3)
    model = train_model(make_corpus(canaries, n_lines=300, seed=3), hidden=48, epochs=25)
    cands = all_secrets()[:30000] + [c["secret"] for c in canaries]
    mean = {}
    for n in (1, 4, 16):
        mean[n] = sum(exposure(model, c, cands)[0] for c in canaries if c["count"] == n) / 2
    assert mean[1] < mean[4] < mean[16]
