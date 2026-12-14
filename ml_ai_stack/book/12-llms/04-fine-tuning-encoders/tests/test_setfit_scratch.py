import torch

from encoder_finetune import BertConfig, Encoder, WordVocab
from setfit_scratch import (all_pair_count, cosine_regression_loss, fewshot_compare, frame_label, make_frame_task,
                            make_setfit_pairs, sample_k_per_class)

VOCAB = WordVocab()


def test_all_pair_count():
    assert all_pair_count(1) == 0 and all_pair_count(5) == 10
    assert all_pair_count(10_000) == 49_995_000


def test_sample_k_per_class_is_stratified_and_unique():
    y = torch.tensor([0] * 30 + [1] * 20 + [2] * 10)
    idx = sample_k_per_class(y, 4, seed=1)
    assert len(idx) == 12 and len(set(idx.tolist())) == 12
    assert torch.bincount(y[idx]).tolist() == [4, 4, 4]


def test_pair_generator_counts_labels_and_balance():
    y = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
    pairs = make_setfit_pairs(y, per_sample=3, seed=0)
    assert len(pairs) == 2 * 3 * len(y)
    for i, j, lab in pairs:
        assert i != j and (lab == 1.0) == bool(y[i] == y[j])
    assert sum(lab for _, _, lab in pairs) == len(pairs) / 2


def test_cosine_loss_is_zero_when_cosine_equals_label():
    u = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    v = torch.tensor([[2.0, 0.0], [0.0, 3.0]])           # cosines 1 and 0
    assert cosine_regression_loss(u, v, torch.tensor([1.0, 0.0])).item() < 1e-12
    assert cosine_regression_loss(u, v, torch.tensor([0.0, 1.0])).item() == 1.0


def test_frame_label():
    assert frame_label(["the", "hot", "soup", "boils", "the", "pan"]) == 0
    assert frame_label(["the", "soup", "boils", "near", "the", "hot", "pan"]) == 1
    assert frame_label(["the", "soup", "and", "the", "pan", "boils"]) == 2


def test_setfit_beats_linear_probe_at_k8_on_a_fixed_seed():
    cfg = BertConfig(vocab_size=len(VOCAB), max_len=12, d_model=64, n_heads=4, n_layers=2)
    torch.manual_seed(0)
    encoder = Encoder(cfg)
    res = fewshot_compare(encoder, cfg, VOCAB, k=8, seed=0, test=make_frame_task(300, VOCAB, seed=999))
    assert res["setfit"] > res["probe"] + 0.03
