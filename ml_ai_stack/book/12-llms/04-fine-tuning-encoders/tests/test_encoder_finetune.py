import numpy as np
import pytest
import torch

from encoder_finetune import (BertConfig, Encoder, MaskedLM, SequenceClassifier, WordVocab, accuracy, clone_classifier,
                              corpus, count_params, extract_features, fit, make_task, run_experiment,
                              set_trainable, train_mlm, weight_drift)
from finetune_solutions import (block_params, fit_gradual, fit_llrd, hidden_after_blocks, layer_features, llrd_groups,
                                probe_accuracies, trainable_by_mode)

VOCAB = WordVocab()
CFG = BertConfig(vocab_size=len(VOCAB), max_len=12, d_model=64, n_heads=4, n_layers=2)


def fresh(mode="all", pool="mean"):
    torch.manual_seed(0)
    m = SequenceClassifier(Encoder(CFG), 4, pool)
    set_trainable(m, mode)
    return m


@pytest.mark.parametrize("mode", ["head", "top1", "top2", "all"])
def test_param_counts_match_formula(mode):
    m = fresh(mode)
    expect = trainable_by_mode(64, 2, 4, len(VOCAB), 12, mode)
    assert count_params(m)[0] == expect
    assert count_params(m)[1] == trainable_by_mode(64, 2, 4, len(VOCAB), 12, "all")


def test_known_counts():
    assert block_params(64) == 49_984
    assert count_params(fresh("head"))[0] == 260
    assert count_params(fresh("top1"))[0] == 50_372


def test_set_trainable_flags_only_the_right_parts():
    m = fresh("top1")
    assert all(p.requires_grad for p in m.head.parameters())
    assert all(p.requires_grad for p in m.encoder.blocks[1].parameters())
    assert not any(p.requires_grad for p in m.encoder.blocks[0].parameters())
    assert not any(p.requires_grad for p in m.encoder.tok.parameters())
    with pytest.raises(ValueError):
        set_trainable(m, "bogus")


def test_head_mode_leaves_encoder_bit_identical():
    train_x, train_y, _, _ = make_task(16, 10, VOCAB)
    m = fresh("head")
    before = [p.detach().clone() for p in m.encoder.parameters()]
    fit(m, train_x, train_y, epochs=3)
    assert all(torch.equal(b, p) for b, p in zip(before, m.encoder.parameters()))
    assert weight_drift(m, m.encoder) == 0.0


def test_full_mode_moves_encoder_and_drift_is_relative_distance():
    train_x, train_y, _, _ = make_task(16, 10, VOCAB)
    m = fresh("all")
    ref = Encoder(CFG)
    ref.load_state_dict(m.encoder.state_dict())
    fit(m, train_x, train_y, epochs=3, lr_encoder=1e-2)
    new = torch.cat([p.detach().flatten() for p in m.encoder.parameters()])
    old = torch.cat([p.detach().flatten() for p in ref.parameters()])
    assert weight_drift(m, ref) == pytest.approx(((new - old).norm() / old.norm()).item())
    assert weight_drift(m, ref) > 0


def test_training_reduces_loss_and_fits_train_set():
    train_x, train_y, _, _ = make_task(32, 10, VOCAB)
    m = fresh("all")
    hist = fit(m, train_x, train_y, epochs=25, lr_encoder=1e-3)
    assert hist[-1] < 0.5 * hist[0]
    assert accuracy(m, train_x, train_y) > 0.9


def test_pooling_ignores_padding_and_cls_pool_differs():
    ids = torch.tensor([VOCAB.encode(["the", "soup", "boils"], 12), VOCAB.encode(["the", "soup", "boils"], 8) + [0] * 4])
    m = fresh("head", "mean")
    m.eval()
    with torch.no_grad():
        z = m.pooled(ids)
    # the second row uses a shorter encode padded by hand: same tokens, so same pooled vector
    assert torch.allclose(z[0], z[1], atol=1e-5)
    c = fresh("head", "cls")
    c.eval()
    with torch.no_grad():
        assert not torch.allclose(c.pooled(ids)[0], z[0])
    with pytest.raises(ValueError):
        SequenceClassifier(Encoder(CFG), 4, "max")


def test_make_task_sides_share_no_content_words():
    tx, ty, vx, vy = make_task(200, 200, VOCAB)
    words = lambda x: {w for row in x.tolist() for w in VOCAB.decode(row)}  # noqa: E731
    from toy_topics import CONTENT_WORDS
    assert not (words(tx) & words(vx) & set(CONTENT_WORDS))
    assert tx.shape == (200, 12) and set(ty.tolist()) == {0, 1, 2, 3}


def test_clone_does_not_alias_pretrained():
    enc = Encoder(CFG)
    m = clone_classifier(enc, CFG, 4)
    with torch.no_grad():
        m.encoder.tok.weight.add_(1.0)
    assert not torch.equal(m.encoder.tok.weight, enc.tok.weight)


def test_extract_features_matches_pooled():
    train_x, _, _, _ = make_task(8, 4, VOCAB)
    m = fresh("head", "mean")
    m.eval()
    with torch.no_grad():
        assert torch.allclose(extract_features(m.encoder, train_x, "mean"), m.pooled(train_x), atol=1e-6)


def test_llrd_groups_rates():
    m = fresh("all")
    g = llrd_groups(m, 1.0, 0.5, 0.1)
    rates = sorted(x["lr"] for x in g)
    assert rates == [0.1, 0.25, 0.5, 1.0, 1.0]
    all_params = [p for x in g for p in x["params"]]
    assert len(all_params) == len({id(p) for p in all_params}) == len(list(m.parameters()))
    train_x, train_y, _, _ = make_task(16, 4, VOCAB)
    fit_llrd(m, train_x, train_y, llrd_groups(m, 1e-3, 0.5, 1e-2), epochs=2)


def test_layer_features_and_final_layernorm():
    train_x, _, _, _ = make_task(8, 4, VOCAB)
    enc = Encoder(CFG)
    feats = layer_features(enc, train_x)
    assert len(feats) == CFG.n_layers + 1 and feats[0].shape == (8, 64)
    with torch.no_grad():
        assert torch.allclose(enc.ln(hidden_after_blocks(enc, train_x)), enc(train_x), atol=1e-6)


def test_fit_gradual_schedule():
    train_x, train_y, _, _ = make_task(16, 4, VOCAB)
    m = fresh("all")
    counts = fit_gradual(m, train_x, train_y, epochs=5)
    d = 64
    assert counts[0] == 260
    assert counts[1] == 260 + 128 + block_params(d)
    assert counts[2] == 260 + 128 + 2 * block_params(d)
    assert counts[3] == counts[4] == count_params(fresh("all"))[0]


@pytest.fixture(scope="module")
def tiny_pretrained():
    """A 1-layer encoder pretrained for 1500 MLM steps (about 8 s)."""
    cfg = BertConfig(vocab_size=len(VOCAB), max_len=12, d_model=32, n_heads=2, n_layers=1)
    sents, _ = corpus(2000, seed=0)
    ids = torch.tensor([VOCAB.encode(s, 12) for s in sents])
    torch.manual_seed(0)
    mlm = MaskedLM(cfg)
    train_mlm(mlm, ids, VOCAB.mask, [0, 1, 2, 3, 4], steps=1500, batch=64, lr=3e-3)
    return cfg, mlm.encoder


def test_pretraining_is_what_transfers_to_unseen_synonyms(tiny_pretrained):
    cfg, enc = tiny_pretrained
    pre = np.mean([run_experiment(enc, cfg, VOCAB, "head", 16, seed=s)["unseen"] for s in range(3)])
    scratch = np.mean([run_experiment(None, cfg, VOCAB, "all", 16, seed=s)["unseen"] for s in range(3)])
    assert pre > 0.7
    assert scratch < 0.4


def test_large_lr_destroys_pretrained_knowledge(tiny_pretrained):
    cfg, enc = tiny_pretrained
    small = np.mean([run_experiment(enc, cfg, VOCAB, "all", 16, lr_encoder=1e-3, seed=s)["unseen"] for s in range(3)])
    big = run_experiment(enc, cfg, VOCAB, "all", 16, lr_encoder=1e-1, seed=0)
    assert small > 0.7
    assert big["drift"] > 5 * run_experiment(enc, cfg, VOCAB, "all", 16, lr_encoder=1e-3, seed=0)["drift"]
    assert big["unseen"] < small


def test_probe_accuracies_runs(tiny_pretrained):
    cfg, enc = tiny_pretrained
    tx, ty, vx, vy = make_task(16, 100, VOCAB)
    accs = probe_accuracies(enc, tx, ty, vx, vy)
    assert len(accs) == cfg.n_layers + 1 and all(0 <= a <= 1 for a in accs)
