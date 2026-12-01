import pytest
import torch

from ner_solutions import (greedy_repair, lenient_vs_strict_spans, n_valid_sequences, per_type_f1, tokens_ignored)
from ner_toolkit import (IGNORE, NAMES, TAG_ID, TAGS, BertConfig, Encoder, NerVocab, TokenClassifier, align_labels,
                         bio_to_spans, count_invalid_transitions, encode_ner, entity_f1, make_ner_data, pieces,
                         predict_word_tags, spans_to_bio, start_mask, token_accuracy, token_loss, train_token_classifier,
                         transition_mask, viterbi)

VOCAB = NerVocab()


def test_spans_bio_round_trip_on_generated_data():
    for words, spans in make_ner_data(200, NAMES, seed=0):
        tags = spans_to_bio(len(words), spans)
        assert bio_to_spans(tags) == spans
        assert count_invalid_transitions(tags) == 0


def test_adjacent_entities_of_one_type_stay_separate():
    tags = spans_to_bio(4, [(0, 1, "PER"), (2, 3, "PER")])
    assert tags == ["B-PER", "I-PER", "B-PER", "I-PER"]
    assert bio_to_spans(tags) == [(0, 1, "PER"), (2, 3, "PER")]


def test_alignment_puts_ignore_on_special_tokens_and_later_pieces():
    words = ["marden", "works", "."]
    ids, word_of = VOCAB.encode_words(words)
    tags = ["B-PER", "O", "O"]
    labels = align_labels(tags, word_of)
    assert labels[0] == IGNORE
    n = sum(1 for w in word_of if w >= 0)
    assert labels[1] == TAG_ID["B-PER"] and labels[2] == TAG_ID["I-PER"]
    assert labels[1 + n] == IGNORE and all(l == IGNORE for l in labels[2 + n:])         # [SEP] and padding
    first_only = align_labels(tags, word_of, label_all_pieces=False)
    assert first_only[2] == IGNORE and first_only[1] == TAG_ID["B-PER"]


def test_pieces_wordpiece_style():
    assert pieces("marden") == ["mar", "##den"]
    assert pieces("works") == ["works"]
    assert len(VOCAB.encode_words(["marden", "."])[0]) == 24


def test_entity_f1_hand_computed():
    gold = [[(0, 1, "PER"), (4, 4, "LOC"), (6, 8, "ORG")]]
    pred = [[(0, 1, "PER"), (4, 4, "ORG"), (6, 7, "ORG")]]
    f = entity_f1(gold, pred)
    assert f["precision"] == pytest.approx(1 / 3) and f["recall"] == pytest.approx(1 / 3) and f["f1"] == pytest.approx(1 / 3)
    assert entity_f1(gold, [[]])["f1"] == 0.0
    assert entity_f1(gold, gold)["f1"] == 1.0


def test_token_accuracy_can_be_high_with_zero_f1():
    gold_spans = [[(0, 0, "PER")]]
    gold = [spans_to_bio(12, gold_spans[0])]
    pred = [["O"] * 12]
    assert token_accuracy(gold, pred) > 0.9 and entity_f1(gold_spans, [[]])["f1"] == 0.0


def test_viterbi_output_has_no_invalid_transition_even_for_adversarial_scores():
    torch.manual_seed(0)
    allowed, start_ok = transition_mask(), start_mask()
    for _ in range(200):
        lp = torch.log_softmax(torch.randn(8, len(TAGS)) * 3, dim=-1)
        path = viterbi(lp, allowed, start_ok)
        assert count_invalid_transitions([TAGS[i] for i in path]) == 0
    lp = torch.full((3, len(TAGS)), -5.0)
    lp[:, TAG_ID["I-PER"]] = 0.0                       # every position prefers I-PER, which cannot start a sequence
    assert TAGS[viterbi(lp, allowed, start_ok)[0]] != "I-PER"


def test_viterbi_equals_argmax_when_argmax_is_valid():
    allowed, start_ok = transition_mask(), start_mask()
    tags = ["B-ORG", "I-ORG", "O", "B-LOC"]
    lp = torch.full((4, len(TAGS)), -6.0)
    for t, tag in enumerate(tags):
        lp[t, TAG_ID[tag]] = -0.1
    assert [TAGS[i] for i in viterbi(lp, allowed, start_ok)] == tags


def test_token_loss_ignores_minus_100():
    logits = torch.randn(2, 5, len(TAGS))
    labels = torch.tensor([[1, 2, IGNORE, IGNORE, IGNORE], [0, IGNORE, IGNORE, IGNORE, IGNORE]])
    keep = labels != IGNORE
    expected = torch.nn.functional.cross_entropy(logits[keep], labels[keep])
    assert token_loss(logits, labels).item() == pytest.approx(expected.item(), rel=1e-6)


def test_training_a_tiny_model_and_frozen_encoder_does_not_move():
    cfg = BertConfig(vocab_size=len(VOCAB), max_len=24, d_model=16, n_heads=2, n_layers=1)
    X, Y, W = encode_ner(make_ner_data(60, NAMES, seed=1), VOCAB)
    enc = Encoder(cfg)
    before = enc.tok.weight.detach().clone()
    model = TokenClassifier(enc, freeze_encoder=True)
    losses = train_token_classifier(model, X, Y, steps=30, batch=30)
    assert losses[-1] < losses[0] and torch.equal(before, enc.tok.weight)
    pred = predict_word_tags(model, X[:3], W[:3], constrained=True)
    assert all(count_invalid_transitions(p) == 0 for p in pred)


def test_exercise_helpers():
    lenient, strict = lenient_vs_strict_spans(["O", "I-PER", "I-PER", "O"])
    assert lenient == [(1, 2, "PER")] and strict == []
    per = per_type_f1([[(0, 0, "PER"), (2, 2, "LOC")]], [[(0, 0, "PER"), (2, 2, "ORG")]], ["PER", "LOC"])
    assert per == {"PER": 1.0, "LOC": 0.0}
    X, Y, _ = encode_ner(make_ner_data(20, NAMES, seed=2), VOCAB)
    X2, Y2, _ = encode_ner(make_ner_data(20, NAMES, seed=2), VOCAB, label_all_pieces=False)
    assert tokens_ignored(Y2) > tokens_ignored(Y)
    assert count_invalid_transitions(greedy_repair(["O", "I-PER", "I-LOC", "I-LOC"])) == 0
    counts = [n_valid_sequences(n) for n in range(1, 5)]
    assert counts == [5, 29, 169, 985]
    assert all(counts[k] == 6 * counts[k - 1] - counts[k - 2] for k in (2, 3))
