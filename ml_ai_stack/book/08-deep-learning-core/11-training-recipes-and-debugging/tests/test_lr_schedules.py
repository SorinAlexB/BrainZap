import math

import numpy as np
import pytest
import torch
from torch.optim import lr_scheduler as S

from lr_schedules import (Plateau, cosine_restarts, exponential_decay, one_cycle, one_cycle_momentum, piecewise_constant,
                          power_decay, restart_steps, step_decay, torch_trace, train_with_schedule)

N = 300


@pytest.mark.parametrize("ours,make", [
    (lambda t: exponential_decay(t, 0.1, 0.98), lambda o: S.ExponentialLR(o, 0.98)),
    (lambda t: power_decay(t, 0.1, 40, 1.5), lambda o: S.LambdaLR(o, lambda t: (1 + t / 40) ** -1.5)),
    (lambda t: step_decay(t, 0.1, 50, 0.5), lambda o: S.StepLR(o, 50, 0.5)),
    (lambda t: piecewise_constant(t, [100, 200], [0.1, 0.03, 0.01]),
     lambda o: S.LambdaLR(o, lambda t: [1, 0.3, 0.1][(t >= 100) + (t >= 200)])),
    (lambda t: cosine_restarts(t, 0.1, 30, 2, 1e-4), lambda o: S.CosineAnnealingWarmRestarts(o, 30, 2, 1e-4)),
    (lambda t: cosine_restarts(t, 0.1, 40, 1), lambda o: S.CosineAnnealingWarmRestarts(o, 40, 1)),
    (lambda t: one_cycle(t, N, 0.1), lambda o: S.OneCycleLR(o, 0.1, total_steps=N)),
    (lambda t: one_cycle(t, N, 0.2, pct_start=0.2, div_factor=10, final_div_factor=100),
     lambda o: S.OneCycleLR(o, 0.2, total_steps=N, pct_start=0.2, div_factor=10, final_div_factor=100)),
])
def test_schedule_matches_torch_for_300_steps(ours, make):
    lrs, _ = torch_trace(make, N, lr=0.1)
    assert np.allclose([ours(t) for t in range(N)], lrs, atol=1e-12, rtol=0)


def test_one_cycle_momentum_matches_torch_and_moves_opposite_to_lr():
    _, moms = torch_trace(lambda o: S.OneCycleLR(o, 0.1, total_steps=N), N, momentum=True)
    mine = [one_cycle_momentum(t, N) for t in range(N)]
    assert np.allclose(mine, moms, atol=1e-12)
    peak = int(np.argmax([one_cycle(t, N, 0.1) for t in range(N)]))
    assert mine[peak] == pytest.approx(min(mine))


def test_restart_steps_and_values_at_restarts():
    assert restart_steps(300, 30, 2) == [30, 90, 210]
    for r in restart_steps(300, 30, 2):
        assert cosine_restarts(r, 0.1, 30, 2) == pytest.approx(0.1)
        assert cosine_restarts(r - 1, 0.1, 30, 2) < 0.1 * 0.01


SEQ = [1.0, 0.9, 0.9, 0.91, 0.9, 0.89, 0.89, 0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]


def test_plateau_fires_exactly_when_torch_does_and_when_it_should():
    for kw in [dict(factor=0.5, patience=2), dict(factor=0.1, patience=1, cooldown=2),
               dict(factor=0.5, patience=0, threshold=0.1, min_lr=0.02)]:
        p = torch.nn.Parameter(torch.zeros(1))
        opt = torch.optim.SGD([p], lr=0.1)
        theirs, ours = S.ReduceLROnPlateau(opt, **kw), Plateau(0.1, **kw)
        for v in SEQ:
            theirs.step(v)
            assert ours.step(v) == pytest.approx(opt.param_groups[0]["lr"], abs=1e-12)
    # scripted: patience 2 means the cut comes on the third consecutive non-improvement
    pl = Plateau(1.0, factor=0.5, patience=2)
    rates = [pl.step(v) for v in [1.0, 0.5, 0.5, 0.5, 0.5, 0.5]]
    assert rates == [1.0, 1.0, 1.0, 1.0, 0.5, 0.5]
    # a steadily improving loss never triggers a cut
    pl = Plateau(1.0, factor=0.5, patience=0)
    assert all(pl.step(1.0 / (k + 1)) == 1.0 for k in range(20))


def test_plateau_respects_min_lr_and_threshold():
    pl = Plateau(0.1, factor=0.1, patience=0, min_lr=0.05)
    pl.step(1.0)
    assert pl.step(1.0) == pytest.approx(0.05) and pl.step(1.0) == pytest.approx(0.05)
    pl = Plateau(0.1, factor=0.5, patience=0, threshold=0.5)
    pl.step(1.0)
    assert pl.step(0.7) == pytest.approx(0.05)         # better, but not by 50%: counts as no improvement


def test_decaying_schedules_beat_constant_on_validation_loss():
    const = train_with_schedule("constant", seed=0)
    for name in ("exponential", "one_cycle", "plateau"):
        assert train_with_schedule(name, seed=0)[1] < const[1]
