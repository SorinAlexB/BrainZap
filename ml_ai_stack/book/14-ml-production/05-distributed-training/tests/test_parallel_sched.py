import numpy as np
import pytest

from parallel_sched import (bubble_fraction, gelu, mlp_reference, mlp_tensor_parallel, mlp_wrong_split,
                            simulate_pipeline)


@pytest.mark.parametrize("p,m", [(2, 2), (4, 8), (4, 32), (8, 16)])
@pytest.mark.parametrize("sched", ["gpipe", "1f1b"])
def test_pipeline_bubble_matches_formula(p, m, sched):
    r = simulate_pipeline(p, m, sched)
    assert r["makespan"] == pytest.approx(2 * (m + p - 1))
    assert r["bubble"] == pytest.approx(bubble_fraction(p, m))


def test_activation_memory_gpipe_vs_1f1b():
    g = simulate_pipeline(4, 8, "gpipe")["peak_activations"]
    f = simulate_pipeline(4, 8, "1f1b")["peak_activations"]
    assert g == [8, 8, 8, 8]
    assert f == [4, 3, 2, 1]


def test_single_stage_has_no_bubble():
    assert simulate_pipeline(1, 5, "gpipe")["bubble"] == pytest.approx(0.0)
    assert bubble_fraction(1, 5) == 0.0


def test_dependencies_respected():
    r = simulate_pipeline(3, 4, "1f1b")
    starts = {(k, i, s): a for s, tl in enumerate(r["timeline"]) for k, i, a, b in tl}
    ends = {(k, i, s): b for s, tl in enumerate(r["timeline"]) for k, i, a, b in tl}
    for i in range(4):
        for s in range(1, 3):
            assert starts[("F", i, s)] >= ends[("F", i, s - 1)]
        for s in range(2):
            assert starts[("B", i, s)] >= ends[("B", i, s + 1)]
        assert starts[("B", i, 2)] >= ends[("F", i, 2)]


@pytest.mark.parametrize("ranks", [1, 2, 4, 8])
def test_tensor_parallel_mlp_equals_reference(ranks):
    rng = np.random.default_rng(0)
    X, A, B = rng.normal(size=(5, 8)), rng.normal(size=(8, 32)), rng.normal(size=(32, 8))
    np.testing.assert_allclose(mlp_tensor_parallel(X, A, B, ranks), mlp_reference(X, A, B), atol=1e-10)


def test_wrong_split_differs():
    rng = np.random.default_rng(0)
    X, A, B = rng.normal(size=(5, 8)), rng.normal(size=(8, 32)), rng.normal(size=(32, 8))
    assert np.abs(mlp_wrong_split(X, A, B, 4) - mlp_reference(X, A, B)).max() > 0.1


def test_gelu_values():
    assert gelu(np.array([0.0]))[0] == 0.0
    assert gelu(np.array([10.0]))[0] == pytest.approx(10.0, abs=1e-6)
    assert gelu(np.array([-10.0]))[0] == pytest.approx(0.0, abs=1e-6)
