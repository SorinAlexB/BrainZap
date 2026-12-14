import numpy as np
import pytest
import torch

from encoder_finetune import TOPIC_NAMES, WordVocab, corpus
from gpt_classifier import (GPT, GPTClassifier, GPTConfig, classify, gpt_classifier, lengths_from_padding,
                            pretrain_causal_lm, run_gpt_experiment, set_gpt_trainable)

VOCAB = WordVocab()
MAX_LEN = 12
CFG = GPTConfig(vocab_size=len(VOCAB), context_length=MAX_LEN, d_model=64, n_heads=4, n_layers=2)


@pytest.fixture(scope="module")
def pretrained():
    torch.set_num_threads(1)
    sents, _ = corpus(1500, seed=0)
    ids = torch.tensor([VOCAB.encode(s, MAX_LEN) for s in sents])
    torch.manual_seed(0)
    gpt = GPT(CFG)
    pretrain_causal_lm(gpt, ids, VOCAB.pad, steps=400)
    return gpt, ids


def test_right_padding_does_not_change_logits_at_last_real_token(pretrained):
    gpt, ids = pretrained
    clf = GPTClassifier(gpt, 4, VOCAB.pad, pool="last").eval()
    with torch.no_grad():
        for row in ids[:8]:
            n = int(lengths_from_padding(row[None], VOCAB.pad))
            assert n < MAX_LEN
            assert torch.allclose(clf(row[None, :n]), clf(row[None]), atol=1e-5)
            longer = torch.cat([row[:n], torch.full((MAX_LEN - n,), VOCAB.pad)])[None]
            assert torch.allclose(clf(longer), clf(row[None]), atol=1e-6)


def test_lengths_from_padding():
    x = torch.tensor([[1, 5, 6, 0, 0], [1, 5, 6, 7, 8]])
    assert lengths_from_padding(x, 0).tolist() == [3, 5]


def test_unsafe_pooling_reads_a_pad_position_in_padded_rows(pretrained):
    gpt, ids = pretrained
    good = GPTClassifier(gpt, 4, VOCAB.pad, "last").eval()
    bad = GPTClassifier(gpt, 4, VOCAB.pad, "last_unsafe").eval()
    bad.head.load_state_dict(good.head.state_dict())
    with torch.no_grad():
        assert not torch.allclose(good(ids[:4]), bad(ids[:4]), atol=1e-4)


def test_last_token_beats_first_token_by_at_least_point_two(pretrained):
    gpt, _ = pretrained
    acc = {pool: np.mean([run_gpt_experiment(gpt, CFG, VOCAB, pool, "last", 16, seed=s)["unseen"] for s in range(2)])
           for pool in ("last", "first")}
    assert acc["last"] - acc["first"] >= 0.2
    assert acc["first"] < 0.4                      # position 0 sees only [CLS]: near chance


def test_last_block_mode_leaves_frozen_parameters_bit_identical(pretrained):
    gpt, _ = pretrained
    from encoder_finetune import make_task
    from gpt_classifier import fit_gpt_classifier
    trx, try_, _, _ = make_task(16, 20, VOCAB, seed=0)
    clf = gpt_classifier(gpt, CFG, 4, VOCAB.pad, "last")
    set_gpt_trainable(clf, "last")
    before = {n: p.detach().clone() for n, p in clf.gpt.named_parameters()}
    fit_gpt_classifier(clf, trx, try_, epochs=3)
    for n, p in clf.gpt.named_parameters():
        frozen = not n.startswith("blocks.1.") and not n.startswith("ln_f.")
        assert torch.equal(p, before[n]) == frozen, n


def test_trainable_counts_by_mode():
    counts = {}
    for mode in ("head", "last", "all"):
        clf = gpt_classifier(None, CFG, 4, VOCAB.pad)
        set_gpt_trainable(clf, mode)
        counts[mode] = sum(p.numel() for p in clf.parameters() if p.requires_grad)
    d = 64
    assert counts["head"] == 4 * d + 4
    assert counts["last"] == counts["head"] + (12 * d * d + 10 * d) + 2 * d
    assert counts["all"] > counts["last"]


def test_classify_returns_label_and_state_dict_round_trip(pretrained):
    gpt, _ = pretrained
    clf = gpt_classifier(gpt, CFG, 4, VOCAB.pad)
    words = "the tune and the gig composes again".split()
    label = classify(clf, VOCAB, words, MAX_LEN, TOPIC_NAMES)
    assert label in TOPIC_NAMES
    other = gpt_classifier(None, CFG, 4, VOCAB.pad)
    other.load_state_dict(clf.state_dict())
    assert classify(other, VOCAB, words, MAX_LEN, TOPIC_NAMES) == label
    long = ["song"] * 50
    assert classify(clf, VOCAB, long, MAX_LEN, TOPIC_NAMES) in TOPIC_NAMES   # truncated to the context


def test_bad_pool_and_mode_rejected():
    with pytest.raises(ValueError):
        GPTClassifier(GPT(CFG), 4, 0, pool="middle")
    with pytest.raises(ValueError):
        set_gpt_trainable(gpt_classifier(None, CFG, 4, 0), "top2")


def test_exercise_six_lora_classifier_counts_and_trains(pretrained):
    from finetune_solutions import lora_gpt_classifier
    from encoder_finetune import make_task
    from gpt_classifier import fit_gpt_classifier
    gpt, _ = pretrained
    clf = lora_gpt_classifier(gpt, CFG, VOCAB.pad, r=4, alpha=8.0)
    trainable = sum(p.numel() for p in clf.parameters() if p.requires_grad)
    assert trainable == (4 * 64 + 4) + 2 * 2 * 4 * (64 + 64)
    trx, try_, ux, uy = make_task(16, 100, VOCAB, seed=0)
    before = clf.gpt.blocks[0].attn.W_q.base.weight.detach().clone()
    fit_gpt_classifier(clf, trx, try_, epochs=20, lr_trunk=1e-2)
    assert torch.equal(before, clf.gpt.blocks[0].attn.W_q.base.weight)
    assert (clf.gpt.blocks[0].attn.W_q.B != 0).any()


def test_accuracy_one_by_one_matches_batched_for_last_token_pooling(pretrained):
    from gpt_classifier import accuracy_one_by_one, _accuracy
    gpt, ids = pretrained
    y = torch.randint(0, 4, (len(ids[:60]),))
    clf = GPTClassifier(gpt, 4, VOCAB.pad, "last")
    torch.manual_seed(0)
    torch.nn.init.normal_(clf.head.weight, std=1.0)          # well-separated logits, no argmax ties
    assert accuracy_one_by_one(clf, ids[:60], y, VOCAB.pad) == pytest.approx(_accuracy(clf, ids[:60], y), abs=1e-6)
