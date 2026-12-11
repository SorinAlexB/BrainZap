import sys
from pathlib import Path

import pytest
import torch

from span_corruption import pad, reconstruct, span_corrupt

S0, EOS = 100, 130


def test_reconstruct_inverts_span_corrupt():
    g = torch.Generator().manual_seed(0)
    for n in (3, 5, 8, 12, 30):
        for rate, mean in ((0.15, 3.0), (0.25, 2.0), (0.5, 2.5)):
            for _ in range(30):
                ids = torch.randint(1, 90, (n,), generator=g).tolist()
                inp, tgt = span_corrupt(ids, rate, mean, S0, EOS, g)
                assert reconstruct(inp, tgt, S0, 20, EOS) == ids
                assert tgt[-1] == EOS and tgt[0] == S0


def test_sentinels_are_used_in_order_once_each_and_never_adjacent():
    g = torch.Generator().manual_seed(1)
    for _ in range(100):
        ids = torch.randint(1, 90, (20,), generator=g).tolist()
        inp, tgt = span_corrupt(ids, 0.3, 3.0, S0, EOS, g)
        sent_in = [t for t in inp if t >= S0]
        sent_tg = [t for t in tgt if S0 <= t < EOS]
        assert sent_in == sent_tg == list(range(S0, S0 + len(sent_in)))
        assert all(not (a >= S0 and b >= S0) for a, b in zip(inp, inp[1:]))     # two spans never touch


def test_corrupted_fraction_matches_the_rate_and_spans_match_the_mean():
    g = torch.Generator().manual_seed(2)
    noise, total, spans = 0, 0, 0
    for _ in range(400):
        ids = torch.randint(1, 90, (40,), generator=g).tolist()
        inp, tgt = span_corrupt(ids, 0.15, 3.0, S0, EOS, g)
        n_sent = sum(1 for t in inp if t >= S0)
        noise += len(tgt) - 1 - n_sent                     # tokens inside the spans
        spans += n_sent
        total += len(ids)
    assert noise / total == pytest.approx(0.15, abs=0.01)
    assert noise / spans == pytest.approx(3.0, abs=0.5)


def test_sequence_lengths():
    g = torch.Generator().manual_seed(3)
    ids = list(range(1, 21))
    inp, tgt = span_corrupt(ids, 0.25, 2.5, S0, EOS, g)
    n_sent = sum(1 for t in inp if t >= S0)
    n_noise = round(0.25 * 20)
    assert len(inp) == 20 - n_noise + n_sent and len(tgt) == n_noise + n_sent + 1


def test_pad():
    p = pad([[1, 2], [3]], 4)
    assert p.tolist() == [[1, 2, 0, 0], [3, 0, 0, 0]]


def test_seq2seq_of_chapter_9_5_learns_a_tiny_span_task():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "09-architectures" / "05-transformer-from-scratch" / "src"))
    from transformer_tiny import Seq2SeqTransformer
    torch.manual_seed(0)
    # one fixed sentence: the model must recover whichever span is hidden
    sent = [10, 11, 12, 13, 14, 15]
    V = 24
    model = Seq2SeqTransformer(V, d_model=32, n_heads=4, d_ff=64, n_layers=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(0)
    first = last = None
    for step in range(150):
        pairs = [span_corrupt(sent, 0.34, 2.0, 20, 21, g) for _ in range(32)]
        src = pad([p[0] for p in pairs], 6)
        tgt = pad([p[1] for p in pairs], 5)
        tgt_in = torch.cat([torch.full((32, 1), 22), tgt[:, :-1]], 1)
        loss = torch.nn.functional.cross_entropy(model(src, tgt_in).reshape(-1, V), tgt.reshape(-1), ignore_index=0)
        opt.zero_grad(); loss.backward(); opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    assert last < 0.5 * first
