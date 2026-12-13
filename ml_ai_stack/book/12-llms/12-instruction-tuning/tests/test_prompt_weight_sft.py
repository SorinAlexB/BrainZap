import pytest
import torch
import torch.nn.functional as F

from prompt_weight_sft import (build_weighted, collate_weighted, few_shot_prompt, prompt_tokens,
                               template_no_trailing_space, weighted_lm_loss)
from sft import IGNORE, PAD, Example, SFTTokenizer, build_example, collate, format_prompt, masked_lm_loss
from sft_gpt import GPTConfig, TinyGPT

TOK = SFTTokenizer()
EXS = [Example("first", "abc", "a"), Example("sort", "hgfedc", "cdefgh"), Example("upper", "gaffe", "GAFFE")]


@pytest.fixture(scope="module")
def logits_and_batches():
    torch.manual_seed(0)
    model = TinyGPT(GPTConfig(vocab_size=TOK.vocab_size, block_size=48))
    out = {}
    for w in (0.0, 0.1, 1.0):
        X, Y, W = collate_weighted([build_weighted(TOK, e, w) for e in EXS])
        out[w] = (model(X), Y, W)
    X2, Y2 = collate([build_example(TOK, e) for e in EXS])
    assert torch.equal(X2, collate_weighted([build_weighted(TOK, e, 0.0) for e in EXS])[0])
    return model(X2), Y2, out


def test_weight_zero_equals_masked_loss(logits_and_batches):
    logits, Y_masked, out = logits_and_batches
    lg, Y, W = out[0.0]
    assert weighted_lm_loss(lg, Y, W).item() == pytest.approx(masked_lm_loss(logits, Y_masked).item(), abs=1e-6)


def test_weight_one_equals_plain_loss_over_real_tokens(logits_and_batches):
    _, _, out = logits_and_batches
    lg, Y, W = out[1.0]
    plain = F.cross_entropy(lg.flatten(0, 1), Y.flatten(), ignore_index=PAD)  # pad labels are the only ones dropped
    assert weighted_lm_loss(lg, Y, W).item() == pytest.approx(plain.item(), abs=1e-6)


def test_weights_sit_on_prompt_targets_and_padding_is_zero():
    x, y, w = build_weighted(TOK, EXS[0], 0.1)
    n_prompt = len(TOK.encode(format_prompt(EXS[0]))) - 1
    assert w[:n_prompt] == [0.1] * n_prompt and w[n_prompt:] == [1.0, 1.0] and len(x) == len(y) == len(w)
    _, _, W = collate_weighted([build_weighted(TOK, e, 0.1) for e in EXS])
    assert (W[0, -3:] == 0).all() and W[1].min() > 0


def test_intermediate_weight_lies_between(logits_and_batches):
    _, _, out = logits_and_batches
    ls = [weighted_lm_loss(*out[w]).item() for w in (0.0, 0.1, 1.0)]
    assert min(ls[0], ls[2]) - 1e-6 <= ls[1] <= max(ls[0], ls[2]) + 1e-6


def test_template_mismatch_and_few_shot_length():
    ex = EXS[0]
    assert format_prompt(ex).endswith("output: ") and template_no_trailing_space(ex).endswith("output:")
    shots = EXS[1:]
    full = few_shot_prompt(shots, ex)
    expected = sum(prompt_tokens(TOK, format_prompt(s)) + len(s.output) + 2 for s in shots) + prompt_tokens(TOK, format_prompt(ex))
    assert prompt_tokens(TOK, full) == expected and full.endswith(format_prompt(ex))
