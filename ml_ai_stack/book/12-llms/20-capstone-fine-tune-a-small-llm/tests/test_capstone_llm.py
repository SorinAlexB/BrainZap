import copy
import re

import pytest
import torch
import torch.nn.functional as F
from statsmodels.stats.proportion import proportion_confint

from capstone_llm import (EOS, IGNORE, PAD, STATEMENTS, TASK_CHARS, TASKS, Example, GPTConfig, LoRALinear,
                          Tokenizer, TinyGPT, add_lora, build_example, collate, count_parameters, exact_match,
                          finetune, make_pretrain_text, make_splits, respond_all, response_loss, text_loss)
from capstone_solutions import (accuracy_by_length, adapter_placement_counts, failures, merge_lora_layers, paired_bootstrap,
                                wilson_interval)

TOK = Tokenizer("abcdefghijklmnopqrstuvwxyz " + TASK_CHARS)


def tiny(seed=0):
    torch.manual_seed(seed)
    return TinyGPT(GPTConfig(TOK.vocab_size, block_size=48, n_layer=1, n_head=2, d_model=16)).eval()


def test_tokenizer_roundtrip_and_specials():
    ids = TOK.encode("task: max\n0123")
    assert TOK.decode(ids) == "task: max\n0123" and min(ids) >= 2
    assert TOK.decode([TOK.stoi["a"], EOS, TOK.stoi["b"]]) == "a"          # stops at <eos>
    assert TOK.decode([PAD, TOK.stoi["a"], PAD]) == "a"


def test_task_rules_and_prompt_template():
    assert TASKS["last"]("4821") == "1" and TASKS["reverse"]("4821") == "1284"
    assert TASKS["max"]("4821") == "8" and TASKS["even"]("4821") == "no" and TASKS["even"]("4822") == "yes"
    ex = Example("reverse", "4821")
    assert ex.prompt == "task: reverse\ninput: 4821\noutput: " and ex.output == "1284"


def test_splits_are_disjoint_sized_and_deterministic():
    train, test = make_splits(500, 100, seed=3)
    assert len(train) == 500 and len(test) == 100 and len(set(test)) == 100
    assert not set(train) & set(test)
    assert all(3 <= len(e.text) <= 5 and set(e.text) <= set("0123456789") for e in train + test)
    assert (train, test) == make_splits(500, 100, seed=3)
    assert make_splits(500, 100, seed=4) != (train, test)


def test_build_example_masks_prompt_and_trains_response_and_eos():
    ex = Example("last", "4821")
    inputs, labels = build_example(TOK, ex)
    n_prompt = len(ex.prompt)
    assert len(inputs) == len(labels) == n_prompt + 1 + 1 - 1          # prompt + '1' + <eos>, one-step shift
    assert labels[: n_prompt - 1] == [IGNORE] * (n_prompt - 1)
    assert labels[n_prompt - 1:] == [TOK.stoi["1"], EOS]
    assert inputs[:n_prompt] == TOK.encode(ex.prompt)


def test_collate_pads_inputs_and_ignores_padding_labels():
    a, b = build_example(TOK, Example("last", "482")), build_example(TOK, Example("reverse", "48215"))
    X, Y = collate([a, b])
    assert X.shape == Y.shape == (2, max(len(a[0]), len(b[0])))
    assert (X[0, len(a[0]):] == PAD).all() and (Y[0, len(a[1]):] == IGNORE).all()


def test_response_loss_matches_manual_average_over_response_tokens():
    model = tiny()
    data = [Example("last", "482"), Example("even", "4821"), Example("reverse", "48215")]
    X, Y = collate([build_example(TOK, e) for e in data])
    with torch.no_grad():
        logp = model(X).log_softmax(-1)
    picked = [-logp[i, t, Y[i, t]].item() for i in range(len(data)) for t in range(Y.shape[1]) if Y[i, t] != IGNORE]
    assert len(picked) == sum(len(e.output) + 1 for e in data)
    assert response_loss(model, TOK, data) == pytest.approx(sum(picked) / len(picked), rel=1e-5)


def test_batched_greedy_decoding_matches_one_at_a_time():
    model = tiny(1)
    data = [Example("last", "482"), Example("max", "4821"), Example("even", "99999"), Example("last", "123")]
    batched = respond_all(model, TOK, data)
    single = [respond_all(model, TOK, [e])[0] for e in data]
    assert batched == single


def test_exact_match_counts_per_task_and_overall():
    class Oracle(torch.nn.Module):
        """Returns logits that put all mass on the next character of the true answer (for a fixed batch)."""

        def __init__(self, data):
            super().__init__()
            self.cfg = GPTConfig(TOK.vocab_size)
            self.table = {tuple(TOK.encode(e.prompt)): TOK.encode(e.output) + [EOS] for e in data}

        def forward(self, ids):
            out = torch.zeros(ids.shape[0], ids.shape[1], TOK.vocab_size)
            for r, row in enumerate(ids.tolist()):
                for plen, ans in ((len(k), v) for k, v in self.table.items() if tuple(row[:len(k)]) == k):
                    nxt = ans[len(row) - plen] if len(row) - plen < len(ans) else EOS
                    out[r, -1, nxt] = 10.0
            return out

    data = [Example("last", "482"), Example("max", "4821"), Example("even", "99999")]
    res = exact_match(Oracle(data), TOK, data)
    assert res == {"even": 1.0, "last": 1.0, "max": 1.0, "all": 1.0}
    bad = Oracle([Example("last", "482")])
    assert exact_match(bad, TOK, [Example("last", "482"), Example("last", "123")])["all"] == 0.5


def test_lora_starts_identical_and_trains_only_adapters():
    base = tiny(2)
    x = torch.randint(2, TOK.vocab_size, (3, 10))
    adapted = add_lora(copy.deepcopy(base), r=2, alpha=4)
    assert torch.equal(adapted(x), base(x))                              # B = 0, so no change at step 0
    trainable = {n for n, p in adapted.named_parameters() if p.requires_grad}
    assert trainable and all(n.endswith((".A", ".B")) for n in trainable)
    d = 16
    expected = sum(2 * (i + o) for i, o in [(d, 3 * d), (d, d), (d, 4 * d), (4 * d, d)])
    assert count_parameters(adapted, trainable_only=True) == expected


def test_finetune_with_lora_leaves_base_weights_untouched_and_lowers_loss():
    train, test = make_splits(200, 40, seed=0)
    model = add_lora(tiny(3), r=4, alpha=8)
    frozen_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    before = response_loss(model, TOK, train)
    losses = finetune(model, TOK, train, steps=30, lr=1e-2)
    assert response_loss(model, TOK, train) < before and len(losses) == 30
    assert all(torch.equal(frozen_before[n], p) for n, p in model.named_parameters() if n in frozen_before)


def test_pretrain_text_excludes_test_inputs_and_matches_rules():
    banned = {"4821", "123", "99999"}
    text = make_pretrain_text(400, banned, seed=1)
    lines = text.strip().split("\n")
    assert len(lines) == 400 and not any(re.search(r"\d+", line).group() in banned for line in lines)
    assert text == make_pretrain_text(400, banned, seed=1)
    assert STATEMENTS["reverse"]("4821") == "4821 reversed is 1284." and STATEMENTS["even"]("45") == "is 45 even? no."


def test_text_loss_is_deterministic_and_about_log_vocab_at_init():
    model = tiny(4)
    data = torch.randint(2, TOK.vocab_size, (2000,))
    a, b = text_loss(model, data), text_loss(model, data)
    assert a == b and abs(a - torch.log(torch.tensor(float(TOK.vocab_size))).item()) < 0.5


# ---- exercise solutions ----------------------------------------------------------------------

@pytest.mark.parametrize("k,n", [(0, 10), (5, 10), (10, 10), (88, 100), (1, 200)])
def test_ex1_wilson_matches_statsmodels(k, n):
    lo, hi = wilson_interval(k, n)
    ref = proportion_confint(k, n, alpha=0.05, method="wilson")
    assert (lo, hi) == pytest.approx(ref, abs=2e-3)       # statsmodels uses z = 1.959964, we use 1.96
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_ex2_failures_and_accuracy_by_length():
    model = tiny(5)
    data = [Example("last", "482"), Example("last", "4821"), Example("max", "48215"), Example("even", "123")]
    wrong = failures(model, TOK, data, limit=2)
    assert len(wrong) <= 2 and all(exp != got for _, exp, got in wrong)
    acc = accuracy_by_length(model, TOK, data)
    assert set(acc) == {3, 4, 5} and all(0 <= v <= 1 for v in acc.values())


def test_ex3_merged_model_gives_same_logits():
    model = add_lora(tiny(6), r=2, alpha=4)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            with torch.no_grad():
                m.B.normal_(0, 0.1)
    x = torch.randint(2, TOK.vocab_size, (2, 12))
    before = model(x)
    merge_lora_layers(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    torch.testing.assert_close(model(x), before, atol=1e-5, rtol=1e-5)
    assert count_parameters(model) == count_parameters(tiny(6))


def test_ex5_paired_bootstrap():
    a = [True] * 80 + [False] * 20
    b = [True] * 60 + [False] * 40
    obs, lo, hi = paired_bootstrap(a, b, n_boot=500, seed=0)
    assert obs == pytest.approx(0.2) and lo < obs < hi and lo > 0
    obs, lo, hi = paired_bootstrap(a, a, n_boot=200)
    assert obs == 0 and lo == hi == 0
    assert paired_bootstrap(a, b, 300, seed=1) == paired_bootstrap(a, b, 300, seed=1)
    with pytest.raises(ValueError):
        paired_bootstrap([True], [True, False])


def test_ex4_adapter_placement_parameter_counts():
    model = TinyGPT(GPTConfig(vocab_size=37))
    counts = adapter_placement_counts(model, r=8, alpha=16)
    assert counts == {"attention (qkv, proj)": 6144, "mlp (fc1, fc2)": 10240, "all four": 16384}
