import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from syntax_parsing_solutions import SuffixTagger, accuracy_by_label, dependency_path, eisner, tree_from_transitions
from syntax_parsing import MostFrequentTagger, is_projective, is_tree, make_treebank, oracle, tag_accuracy


def test_suffix_tagger_fixes_unknown_words():
    tb = make_treebank(600, seed=2)
    train, test = tb[:100], tb[100:]
    seen = {w for x in train for w in x[0]}
    mask = [[w not in seen for w in x[0]] for x in test]
    gold = [x[1] for x in test]
    base = tag_accuracy([MostFrequentTagger().fit(train).tag(x[0]) for x in test], gold, mask)
    suf = tag_accuracy([SuffixTagger().fit(train).tag(x[0]) for x in test], gold, mask)
    assert suf > base + 0.5


def test_accuracy_by_label():
    acc = accuracy_by_label([[2, 0, 2]], [[2, 0, 1]], [["nsubj", "root", "obj"]])
    assert acc == {"nsubj": 1.0, "obj": 0.0, "root": 1.0}


def test_tree_from_transitions_inverts_oracle():
    for words, tags, heads, labels in make_treebank(30, seed=3):
        acts = [(a, lab) for _, _, a, lab in oracle(heads, labels)]
        assert tree_from_transitions(acts, len(words)) == (heads, labels)


def test_eisner_finds_best_projective_tree():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 4
        S = rng.normal(size=(n + 1, n + 1))
        cands = [hs for hs in itertools.product(range(n + 1), repeat=n)
                 if all(h != d for d, h in enumerate(hs, 1)) and is_tree(list(hs), single_root=False) and is_projective(list(hs))]
        best = max(sum(S[h, d] for d, h in enumerate(hs, 1)) for hs in cands)
        ours = eisner(S)
        assert is_tree(ours, single_root=False) and is_projective(ours)
        assert sum(S[h, d] for d, h in enumerate(ours, 1)) == pytest.approx(best)


def test_dependency_path():
    heads = [2, 0, 2, 5, 3]     # 1->2, 2 root, 3->2, 4->5, 5->3
    assert dependency_path(heads, 1, 4) == [1, 2, 3, 5, 4]
    assert dependency_path(heads, 4, 3) == [4, 5, 3]
