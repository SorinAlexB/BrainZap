import random

import pytest
import torch

from bert_mini import BertConfig, Encoder, MaskedLM, SelfAttention, mask_tokens, mean_pool, mlm_loss, train_mlm
from bert_solutions import (albert_ratio, changed_positions, encoder_param_count, make_causal, mask_rates,
                            pseudo_log_likelihood, replaced_labels)
from toy_topics import CONTENT_WORDS, SYNONYM, WORD_TOPIC, WordVocab, corpus, paraphrase

VOCAB = WordVocab()
SPECIAL = [0, 1, 2, 3, 4]


def encode(sents, max_len=12):
    return torch.tensor([VOCAB.encode(s, max_len) for s in sents])


@pytest.fixture(scope="module")
def trained():
    sents, _ = corpus(2000, seed=0)
    torch.manual_seed(0)
    model = MaskedLM(BertConfig(vocab_size=len(VOCAB), d_model=32, n_heads=4, n_layers=2))
    losses = train_mlm(model, encode(sents), VOCAB.mask, SPECIAL, steps=400, batch=64, lr=3e-3)
    return model, losses


def test_toy_language_is_consistent():
    assert len(CONTENT_WORDS) == 104 and len(VOCAB) == 119
    assert all(SYNONYM[SYNONYM[w]] == w and WORD_TOPIC[SYNONYM[w]] == WORD_TOPIC[w] for w in CONTENT_WORDS)
    s = "the hot soup boils near the pan today".split()
    assert all(a != b for a, b in zip(s, paraphrase(s)) if a in WORD_TOPIC)
    assert VOCAB.decode(VOCAB.encode(s, 12))[1:len(s) + 1] == s


def test_mask_tokens_rates_and_specials():
    ids = encode(corpus(3000, seed=2)[0])
    g = torch.Generator().manual_seed(0)
    corrupted, labels = mask_tokens(ids, VOCAB.mask, len(VOCAB), SPECIAL, g)
    chosen = labels != -100
    ordinary = ids > 4
    assert not chosen[~ordinary].any()                       # specials are never targets
    assert torch.equal(corrupted[~chosen], ids[~chosen])     # unchosen positions untouched
    assert torch.equal(labels[chosen], ids[chosen])
    rates = mask_rates(0.15, len(VOCAB) - 5)
    n = ordinary.sum().item()
    p_hat = chosen.sum().item() / n
    assert abs(p_hat - rates["target"]) < 4 * (0.15 * 0.85 / n) ** 0.5
    frac_mask = (corrupted[chosen] == VOCAB.mask).float().mean().item()
    assert abs(frac_mask - 0.8) < 0.03
    assert (corrupted[chosen] > 4).logical_or(corrupted[chosen] == VOCAB.mask).all()  # random ids are ordinary


def test_mask_rates_sum_to_one():
    r = mask_rates(0.15, 114)
    assert r["mask"] == pytest.approx(0.12)
    assert r["mask"] + r["random_changed"] + r["input_unchanged"] == pytest.approx(1.0)
    assert r["target_unchanged"] == pytest.approx(0.015 + 0.015 / 114)


def test_attention_matches_torch_multihead():
    cfg = BertConfig(vocab_size=10, d_model=32, n_heads=4)
    torch.manual_seed(0)
    ours = SelfAttention(cfg)
    ref = torch.nn.MultiheadAttention(32, 4, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(ours.qkv.weight)
        ref.in_proj_bias.copy_(ours.qkv.bias)
        ref.out_proj.weight.copy_(ours.out.weight)
        ref.out_proj.bias.copy_(ours.out.bias)
    x = torch.randn(2, 12, 32)
    pad = torch.zeros(2, 12, dtype=torch.bool)
    pad[0, 7:] = True
    theirs, _ = ref(x, x, x, key_padding_mask=pad)
    torch.testing.assert_close(ours(x, pad), theirs, atol=1e-5, rtol=1e-5)


def test_padding_does_not_change_real_outputs():
    torch.manual_seed(0)
    enc = Encoder(BertConfig(vocab_size=len(VOCAB), max_len=16)).eval()
    words = "the cold rain falls the sky".split()
    short, long = encode([words], 9), encode([words], 16)
    n = len(words) + 2
    torch.testing.assert_close(enc(short)[0, :n], enc(long)[0, :n], atol=1e-5, rtol=1e-5)
    pooled = mean_pool(enc(long), long)
    torch.testing.assert_close(pooled[0], enc(long)[0, :n].mean(0), atol=1e-6, rtol=1e-6)


def test_mlm_loss_ignores_unchosen_positions():
    torch.manual_seed(0)
    model = MaskedLM(BertConfig(vocab_size=len(VOCAB)))
    ids = encode(corpus(4, seed=3)[0])
    labels = torch.full_like(ids, -100)
    labels[:, 2] = ids[:, 2]
    logits = model(ids)
    manual = torch.nn.functional.cross_entropy(logits[:, 2], ids[:, 2])
    torch.testing.assert_close(mlm_loss(model, ids, labels), manual)


def test_training_beats_unigram_baseline(trained):
    model, losses = trained
    assert sum(losses[:20]) / 20 > 3.4
    assert sum(losses[-50:]) / 50 < 2.6        # unigram (context-free) loss is about 3.8


def test_param_formula_matches_module_and_bert_base():
    for d, L in [(32, 1), (64, 2), (48, 3)]:
        enc = Encoder(BertConfig(vocab_size=119, max_len=12, d_model=d, n_heads=4, n_layers=L))
        assert encoder_param_count(119, 12, d, L) == sum(p.numel() for p in enc.parameters())
    base = encoder_param_count(30522, 512, 768, 12, n_segments=2, pooler=True)
    assert base == 109_482_240


def test_bidirectional_vs_causal():
    torch.manual_seed(0)
    enc = Encoder(BertConfig(vocab_size=len(VOCAB)))
    a = encode(["the hot soup boils the pan".split()])
    b = encode(["the hot soup boils the pot".split()])
    assert changed_positions(enc, a, b) == list(range(12))   # padding outputs also read the edited word
    make_causal(enc)
    assert changed_positions(enc, a, b) == list(range(6, 12))  # only the edited position (6) and later


def test_pseudo_log_likelihood(trained):
    model, _ = trained
    ids = torch.tensor(VOCAB.encode("the cold rain falls the sky".split(), 12))
    manual = 0.0
    with torch.no_grad():
        for i in range(1, 7):
            x = ids.clone()
            x[i] = VOCAB.mask
            manual += model(x[None]).log_softmax(-1)[0, i, ids[i]].item()
    assert pseudo_log_likelihood(model, ids, VOCAB.mask, SPECIAL) == pytest.approx(manual, abs=1e-4)

    rng = random.Random(0)
    wins = 0
    sents = corpus(60, seed=5)[0]
    for s in sents:
        shuffled = s[:]
        while shuffled == s:
            rng.shuffle(shuffled)
        real = pseudo_log_likelihood(model, torch.tensor(VOCAB.encode(s, 12)), VOCAB.mask, SPECIAL)
        fake = pseudo_log_likelihood(model, torch.tensor(VOCAB.encode(shuffled, 12)), VOCAB.mask, SPECIAL)
        wins += real > fake
    assert wins >= 54


def test_replaced_labels_and_albert_ratio():
    assert replaced_labels([3, 7, 7, 2], [3, 9, 7, 5]) == [0, 1, 0, 1]
    r = albert_ratio(30000, 512, 768, 12, 128)
    assert abs(r - 11_094_016 / 108_489_216) < 1e-9 and r < 0.11
