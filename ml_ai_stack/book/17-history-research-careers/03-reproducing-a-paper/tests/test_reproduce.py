import numpy as np
import pytest
import torch
from scipy import stats
from statsmodels.stats.multitest import multipletests

from reproduce import (Config, Deviation, MLP, ReproductionReport, deterministic_probs,
                       make_split, mc_dropout_probs, paired_comparison, run, run_seeds,
                       summarize, train_model)
from reproduction_solutions import (early_stopping_run, holm_adjust, mc_agreement,
                                    seeds_needed)

FAST = Config(hidden=(32,), epochs=4)


@pytest.fixture(scope="module")
def data():
    return make_split(0)


def test_split_shapes_disjoint_and_all_classes_present(data):
    assert [len(data[k][0]) for k in ("train", "val", "test")] == [400, 300, 719]
    for k in data:
        X, y = data[k]
        assert X.shape[1] == 64 and X.min() >= 0 and X.max() <= 1
        assert set(y.tolist()) == set(range(10))
    # all 1797 images are distinct, so the three splits must share no image
    rows = {k: {tuple(r) for r in data[k][0].tolist()} for k in data}
    assert not (rows["train"] & rows["test"]) and not (rows["train"] & rows["val"]) and not (rows["val"] & rows["test"])


def test_split_is_reproducible_and_depends_on_seed():
    a, b, c = make_split(0), make_split(0), make_split(1)
    assert torch.equal(a["test"][0], b["test"][0])
    assert not torch.equal(a["test"][0], c["test"][0])


def test_same_seed_same_result_different_seed_differs(data):
    cfg = Config(hidden=(32,), epochs=4, drop_hidden=0.5)
    assert run(cfg, data, 3) == run(cfg, data, 3)
    assert run(cfg, data, 3) != run(cfg, data, 4)


def test_model_learns(data):
    out = run(Config(hidden=(64,), epochs=20), data, 0)
    assert out["test_acc"] > 0.85 and out["train_acc"] > 0.95


def test_dropout_is_off_in_eval_mode(data):
    cfg = Config(hidden=(32,), drop_hidden=0.5, drop_input=0.2, epochs=2)
    model = train_model(cfg, data, 0)
    model.eval()
    X = data["test"][0][:20]
    assert torch.equal(model(X), model(X))
    model.train()
    assert not torch.equal(model(X), model(X))


def test_weight_scaling_is_exact_for_a_linear_model():
    # With no hidden layers, E over input masks of the logits equals the deterministic logits.
    torch.manual_seed(0)
    model = MLP(Config(hidden=(), drop_input=0.5))
    X = torch.rand(5, 64)
    model.train()
    avg = torch.stack([model(X) for _ in range(20000)]).mean(0)
    model.eval()
    assert torch.allclose(avg, model(X), atol=0.05)


def test_mc_and_scaling_agree_more_with_more_samples(data):
    cfg = Config(hidden=(64,), drop_hidden=0.5, epochs=15)
    model = train_model(cfg, data, 0)
    X = data["test"][0]
    p = mc_dropout_probs(model, X, 50)
    assert torch.allclose(p.sum(1), torch.ones(len(X)), atol=1e-5)
    assert torch.allclose(deterministic_probs(model, X).sum(1), torch.ones(len(X)), atol=1e-5)
    agree = mc_agreement(model, X, [1, 50])
    assert agree[1] >= agree[0] and agree[1] > 0.9


def test_summarize_matches_numpy_and_ci_contains_mean():
    x = np.array([0.94, 0.95, 0.96, 0.95, 0.97, 0.93])
    s = summarize(x)
    assert s["mean"] == pytest.approx(x.mean()) and s["std"] == pytest.approx(x.std(ddof=1))
    assert s["ci_low"] <= s["mean"] <= s["ci_high"]
    ref = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    assert s["ci_low"] == pytest.approx(ref[0]) and s["ci_high"] == pytest.approx(ref[1])
    assert summarize(x) == summarize(x)


def test_paired_comparison_matches_scipy():
    a = np.array([0.96, 0.95, 0.97, 0.96, 0.955, 0.965])
    b = np.array([0.95, 0.95, 0.96, 0.955, 0.95, 0.96])
    r = paired_comparison(a, b)
    ref = stats.ttest_rel(a, b)
    assert r["p_value"] == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert r["ci_low"] == pytest.approx(ci.low) and r["ci_high"] == pytest.approx(ci.high)
    assert r["wins"] == 5 and r["mean_diff"] == pytest.approx((a - b).mean())


def test_run_seeds_returns_one_value_per_seed(data):
    xs = run_seeds(FAST, data, range(3))
    assert xs.shape == (3,) and ((0 <= xs) & (xs <= 1)).all()


def test_report_markdown():
    rep = ReproductionReport("Dropout (2014)", claims=["C1", "C2"], results={"C1": "supported"},
                             deviations=[Deviation("data", "MNIST", "digits", "CPU budget", "smaller gaps")])
    md = rep.to_markdown()
    assert "- **C1**: supported" in md and "- **C2**: not tested" in md
    assert "| data | MNIST | digits | CPU budget | smaller gaps |" in md


# --- solutions -----------------------------------------------------------------------------

def test_seeds_needed():
    assert seeds_needed(0.4, 0.2) == 16
    assert seeds_needed(0.4, 0.1) == 62


def test_holm_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.5, 0.002]
    ref = multipletests(p, method="holm")[1]
    assert holm_adjust(p) == pytest.approx(ref.tolist())
    assert holm_adjust([0.9]) == [0.9]


def test_early_stopping_run(data):
    cfg = Config(hidden=(32,), epochs=6)
    r = early_stopping_run(cfg, data, 0)
    assert 1 <= r["epoch"] <= 6 and r["test_acc"] > 0.7
    assert r == early_stopping_run(cfg, data, 0)
