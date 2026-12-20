import itertools

import numpy as np
import pytest

from syntax_parsing import (HMMTagger, MostFrequentTagger, PerceptronTagger, TransitionParser, GraphParser, apply,
                            attach_baseline, attachment_scores, chu_liu_edmonds, is_projective, is_tree, legal,
                            make_treebank, oracle, pp_accuracy, tag_accuracy, to_conllu)

TB = make_treebank(700, seed=1)
TRAIN, TEST = TB[:500], TB[500:]


def test_treebank_is_valid():
    assert all(is_tree(h) and is_projective(h) for _, _, h, _ in TB)
    assert all(len(w) == len(t) == len(h) == len(l) for w, t, h, l in TB)
    assert to_conllu(*TB[0]).count("\n") == len(TB[0][0]) - 1


def test_tree_and_projectivity_checks():
    assert is_tree([2, 0, 2]) and not is_tree([2, 1, 0]) and not is_tree([0, 0])
    assert is_projective([2, 0, 2, 3, 2]) and not is_projective([3, 4, 0, 3])


def test_taggers_beat_baseline():
    gold = [x[1] for x in TEST]
    base = tag_accuracy([MostFrequentTagger().fit(TRAIN).tag(x[0]) for x in TEST], gold)
    for m in (HMMTagger(), PerceptronTagger()):
        m.fit(TRAIN)
        assert tag_accuracy([m.tag(x[0]) for x in TEST], gold) > base + 0.05


def test_oracle_roundtrip_and_legality():
    for words, tags, heads, labels in TB[:100]:
        got, gotl = [None] * len(words), [None] * len(words)
        stack, buffer = [0], list(range(1, len(words) + 1))
        for _, _, a, lab in oracle(heads, labels):
            assert a in legal(stack, buffer)
            apply(a, lab, stack, buffer, got, gotl)
        assert got == heads and gotl == labels and stack == [0] and not buffer
    with pytest.raises(ValueError):
        list(oracle([3, 4, 0, 3], ["a", "b", "root", "c"]))


def test_chu_liu_edmonds_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = 4
        S = rng.normal(size=(n + 1, n + 1))
        best = max((hs for hs in itertools.product(range(n + 1), repeat=n)
                    if all(h != d for d, h in enumerate(hs, 1)) and is_tree(list(hs), single_root=False)),
                   key=lambda hs: sum(S[h, d] for d, h in enumerate(hs, 1)))
        ours = chu_liu_edmonds(S)
        assert is_tree(ours, single_root=False)
        assert sum(S[h, d] for d, h in enumerate(ours, 1)) == pytest.approx(sum(S[h, d] for d, h in enumerate(best, 1)))


def test_parsers_and_metrics():
    T, H, L = [x[1] for x in TEST], [x[2] for x in TEST], [x[3] for x in TEST]
    assert attachment_scores(H, L, H, L, tags=T) == (1.0, 1.0)
    tp = TransitionParser().fit(TRAIN[:300])
    out = [tp.parse(x[0], x[1]) for x in TEST]
    assert attachment_scores([o[0] for o in out], [o[1] for o in out], H, L, tags=T)[0] > 0.9
    gp = GraphParser().fit(TRAIN[:200])
    mst = [gp.parse(x[0], x[1]) for x in TEST]
    assert all(is_tree(m) for m in mst)
    assert pp_accuracy(mst, TEST) > pp_accuracy([attach_baseline(s, "verb") for s in TEST], TEST)
