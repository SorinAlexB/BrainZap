import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from finetune_practice_solutions import (accumulation_gap_with_batchnorm, best_replay, budget_13b, longest_sequence,
                                         min_gpus)
from finetune_practice import training_memory, transformer_activation_bytes


def test_budget_13b():
    b = budget_13b()
    assert b == {"full": 208.0, "lora": 26.4, "qlora": 6.9}


def test_min_gpus():
    assert min_gpus(208e9, 80e9) == 3
    assert min_gpus(72e9, 80e9) == 1
    assert min_gpus(72.1e9, 80e9) == 2


def test_longest_sequence_fits_and_is_maximal():
    s = longest_sequence(24)
    state = training_memory(7e9, 16_777_216, "int4").total
    assert s % 256 == 0 and s > 0
    assert transformer_activation_bytes(s, 1, 4096, 32, 32) + state <= 24e9
    assert transformer_activation_bytes(s + 256, 1, 4096, 32, 32) + state > 24e9
    assert longest_sequence(48) < 2 * s


def test_best_replay_is_interior():
    best, scores = best_replay((0.0, 0.25, 0.75))
    assert best == 0.25
    assert scores[0.25] > scores[0.0] and scores[0.25] > scores[0.75]


def test_batchnorm_breaks_accumulation():
    assert accumulation_gap_with_batchnorm(4) > 1e-3
