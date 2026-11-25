import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from repro import (capture_environment, check_deterministic, diff_environments, fingerprint,
                   hash_split, seed_everything)
from repro_solutions import build_vocab, group_split, seed_verdict, seeded_shuffle, welch_t


def test_seed_everything_repeats_all_generators():
    seed_everything(7)
    a = (random.random(), np.random.rand(), torch.rand(3).tolist())
    rng = seed_everything(7)
    b = (random.random(), np.random.rand(), torch.rand(3).tolist())
    assert a == b
    assert rng.random() == np.random.default_rng(7).random()


def test_fingerprint_detects_tiny_change_and_dtype():
    t = torch.zeros(4)
    f0 = fingerprint(t)
    assert f0 == fingerprint(torch.zeros(4))
    assert f0 != fingerprint(torch.zeros(4, dtype=torch.float64))
    assert f0 != fingerprint(torch.zeros(2, 2))
    t[0] = 1e-30
    assert f0 != fingerprint(t)
    assert fingerprint(np.arange(3)) != fingerprint(np.arange(3).astype(np.int32))


def test_fingerprint_module_matches_state_dict():
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 2)
    assert fingerprint(m) == fingerprint(m.state_dict())


def _train(seed):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    x = torch.randn(64, 4)
    y = x.sum(1, keepdim=True)
    for _ in range(20):
        opt.zero_grad()
        torch.nn.functional.mse_loss(m(x), y).backward()
        opt.step()
    return m


def test_check_deterministic():
    assert check_deterministic(lambda: _train(3))
    counter = iter(range(100))
    assert not check_deterministic(lambda: _train(next(counter)))
    with pytest.raises(ValueError):
        check_deterministic(lambda: 1, runs=1)


def test_environment_capture_is_json_and_diffable():
    env = capture_environment(packages=("numpy", "surely-not-a-package"))
    json.dumps(env)
    assert env["packages"]["numpy"] == np.__version__
    assert env["packages"]["surely-not-a-package"] is None
    other = json.loads(json.dumps(env))
    assert diff_environments(env, other) == {}
    other["packages"]["numpy"] = "0.0"
    del other["os"]
    d = diff_environments(env, other)
    assert set(d) == {"packages.numpy", "os"}
    assert d["os"] == (env["os"], None)


def test_hash_split_stable_and_proportional():
    keys = [f"k{i}" for i in range(20_000)]
    first = [hash_split(k, 0.3) for k in keys]
    assert first == [hash_split(k, 0.3) for k in keys]
    share = first.count("test") / len(keys)
    assert abs(share - 0.3) < 0.015
    assert all(hash_split(k, 0.0) == "train" for k in keys[:100])
    assert all(hash_split(k, 1.0) == "test" for k in keys[:100])
    with pytest.raises(ValueError):
        hash_split("x", 1.5)


def test_seeded_shuffle_private_state():
    random.seed(123)
    expected_next = random.random()
    random.seed(123)
    s1 = seeded_shuffle(range(20), 5)
    assert random.random() == expected_next  # global generator untouched
    assert s1 == seeded_shuffle(range(20), 5)
    assert sorted(s1) == list(range(20))
    assert s1 != seeded_shuffle(range(20), 6)


def test_build_vocab_order_and_hash_seed_independence():
    texts = ["b a c", "a c", "a d"]
    assert build_vocab(texts) == {"a": 0, "c": 1, "b": 2, "d": 3}
    assert build_vocab(texts, min_count=2) == {"a": 0, "c": 1}
    sol = Path(__file__).parent.parent / "solutions"
    code = (f"import sys; sys.path.insert(0, {str(sol)!r}); from repro_solutions import build_vocab;"
            "print(build_vocab(['z y x w', 'v u t s', 'r q p o']))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": str(s)}).stdout for s in range(4)}
    assert len(outs) == 1


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a = list(rng.normal(0.90, 0.01, 5))
    b = list(rng.normal(0.92, 0.02, 7))
    t, df = welch_t(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    assert t == pytest.approx(ref.statistic, rel=1e-10)
    assert df == pytest.approx(ref.df, rel=1e-10)


def test_seed_verdict():
    assert seed_verdict([0.90, 0.91, 0.90, 0.89], [0.95, 0.96, 0.95, 0.94]) == "b better"
    assert seed_verdict([0.95, 0.96, 0.95, 0.94], [0.90, 0.91, 0.90, 0.89]) == "a better"
    assert seed_verdict([0.90, 0.92, 0.91], [0.91, 0.90, 0.92]) == "no clear difference"


def test_group_split_keeps_groups_and_is_stable():
    rows = [(f"patient{i % 300}", j) for i, j in enumerate(range(3000))]
    train, test = group_split(rows, lambda r: r[0], 0.25)
    assert len(train) + len(test) == len(rows)
    assert not {r[0] for r in train} & {r[0] for r in test}
    more = rows + [(f"patient{i}", -1) for i in range(300, 400)]
    train2, test2 = group_split(more, lambda r: r[0], 0.25)
    assert set(test) <= set(test2) and set(train) <= set(train2)
