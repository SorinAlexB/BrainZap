import torch

from packing_mask import (block_causal_mask, document_ids, make_streams, packed_forward, reset_positions,
                          single_document_loss, train_packed)
from pretrain_gpt import TinyConfig, TinyGPT

EOT = 9
X = torch.tensor([[1, 2, EOT, 3, 4, 5, EOT, 6], [EOT, 1, 2, 3, EOT, EOT, 4, 5]])


def test_document_ids_end_with_their_eot():
    assert document_ids(X, EOT)[0].tolist() == [0, 0, 0, 1, 1, 1, 1, 2]


def test_mask_is_same_document_and_causal():
    mask = block_causal_mask(X, EOT)
    doc = document_ids(X, EOT)
    for b in range(X.shape[0]):
        for i in range(X.shape[1]):
            for j in range(X.shape[1]):
                assert bool(mask[b, i, j]) == (doc[b, i] == doc[b, j] and j <= i)


def test_positions_restart_after_each_eot():
    assert reset_positions(X, EOT)[0].tolist() == [0, 1, 2, 0, 1, 2, 3, 0]
    assert reset_positions(X, EOT)[1].tolist() == [0, 0, 1, 2, 3, 0, 0, 1]


def test_isolation_blocks_leakage_but_naive_packing_leaks():
    torch.manual_seed(0)
    model = TinyGPT(TinyConfig(10, context=8, d_model=16, n_heads=2, n_layers=2)).eval()
    x2 = X[:1].clone()
    x2[0, 0] = 7  # change a token of document 0
    with torch.no_grad():
        iso = (packed_forward(model, X[:1], EOT) - packed_forward(model, x2, EOT))[0, 3:]
        naive = (packed_forward(model, X[:1], EOT, isolate=False) - packed_forward(model, x2, EOT, isolate=False))[0, 3:]
    assert iso.abs().max() == 0          # later documents are unaffected
    assert naive.abs().max() > 0         # naive packing lets them see it


def test_isolated_forward_equals_running_the_document_alone():
    torch.manual_seed(1)
    model = TinyGPT(TinyConfig(10, context=8, d_model=16, n_heads=2, n_layers=2)).eval()
    with torch.no_grad():
        packed = packed_forward(model, X[:1], EOT)[0, 3:7]
        alone = packed_forward(model, X[:1, 3:7], EOT)[0]
    assert torch.allclose(packed, alone, atol=1e-6)


def test_streams_and_training_run():
    text = "alpha beta gamma delta epsilon.\n\n" * 30 + "zeta eta theta iota kappa lambda.\n\n" * 10
    stream, vdocs, V = make_streams(text)
    assert V == len(set(text)) + 1 and stream[-1].item() == V - 1 and len(vdocs) > 0
    torch.manual_seed(0)
    model = TinyGPT(TinyConfig(V, context=16, d_model=16, n_heads=2, n_layers=1))
    losses = train_packed(model, stream, V - 1, steps=40, isolate=True, batch=8)
    assert losses[-1] < losses[0]
    assert single_document_loss(model, vdocs, V - 1) < 5
