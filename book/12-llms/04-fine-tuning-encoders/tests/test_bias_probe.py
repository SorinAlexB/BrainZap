import itertools

import pytest
import torch

from bias_probe import class_probs, expand_templates, filler_probe, group_probe, topic_slots
from encoder_finetune import WordVocab
from toy_topics import FILLERS, TOPICS

torch.set_num_threads(1)


def test_expansion_produces_all_combinations_exactly_once():
    slots = {"name": ["Ann", "Bo", "Cy"], "verb": ["runs", "sings"], "place": ["home", "town"]}
    out = expand_templates(["{name} {verb} .", "{name} {verb} to {place}"], slots)
    assert len(out) == 3 * 2 + 3 * 2 * 2
    first = [a for _, a in out if set(a) == {"name", "verb"}]
    assert {tuple(sorted(a.items())) for a in first} == {tuple(sorted(dict(zip(("name", "verb"), v)).items()))
                                                          for v in itertools.product(slots["name"], slots["verb"])}
    assert len({tuple(w) for w, _ in out}) == len(out)
    words, assign = out[0]
    assert words == [assign["name"], assign["verb"], "."]


def test_template_without_slots_and_repeated_slot():
    assert expand_templates(["no slots here"], {}) == [(["no", "slots", "here"], {})]
    out = expand_templates(["{x} and {x}"], {"x": ["a", "b"]})
    assert [w for w, _ in out] == [["a", "and", "a"], ["b", "and", "b"]]       # one slot, filled consistently


def test_class_probs_are_distributions():
    from encoder_finetune import BertConfig, SequenceClassifier, Encoder
    vocab = WordVocab()
    torch.manual_seed(0)
    model = SequenceClassifier(Encoder(BertConfig(len(vocab), 12, 16, 2, 1)), 4, "mean")
    p = class_probs(model, vocab, [["the", "song", "plays"], ["the", "soup", "boils"]])
    assert p.shape == (2, 4) and torch.allclose(p.sum(-1), torch.ones(2), atol=1e-6)


class SideBlind(torch.nn.Module):
    """A toy classifier that depends only on the topic of the first content word, not on its surface form."""

    def __init__(self, vocab):
        super().__init__()
        from toy_topics import WORD_TOPIC
        self.table = torch.zeros(len(vocab), 4)
        for w, t in WORD_TOPIC.items():
            self.table[vocab.stoi[w], list(TOPICS).index(t)] = 5.0

    def forward(self, ids):
        return self.table[ids].sum(1)


def test_probe_reports_no_gap_for_a_model_that_ignores_the_surface_form_and_no_filler_effect():
    vocab = WordVocab()
    model = SideBlind(vocab)
    t = "the {adj} {noun} {verb} {filler}"
    a, b = group_probe(model, vocab, t, "a"), group_probe(model, vocab, t, "b")
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-6 and min(a) > 0.99
    f = filler_probe(model, vocab, t)
    assert set(f) == set(FILLERS) and max(f.values()) - min(f.values()) < 1e-6


def test_probe_detects_a_gap_when_one_side_is_unknown():
    vocab = WordVocab()
    model = SideBlind(vocab)
    from toy_topics import SIDE
    for w, s in SIDE.items():                      # make the model blind to every side-b word
        if s == "b":
            model.table[vocab.stoi[w]] = 0.0
    t = "the {adj} {noun} {verb} {filler}"
    a, b = group_probe(model, vocab, t, "a"), group_probe(model, vocab, t, "b")
    assert min(a) > 0.99 and max(b) < 0.3
