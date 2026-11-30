import numpy as np
from sklearn.linear_model import LogisticRegression

from sentiment_sequences import (MAX_LEN, PAD, WORD_ID, bag_of_words, lstm_predict, make_dataset, make_review,
                                 train_lstm)


def test_labels_follow_the_rules():
    rng = np.random.default_rng(0)
    for _ in range(50):
        words, y = make_review(rng, "negation")
        w = words[words.index("not") + 1]
        assert y == int(w in ("bad", "awful", "poor", "dull", "weak", "slow"))
        words, y = make_review(rng, "contrast")
        after = words[words.index("but") + 1]
        assert y == int(after in ("good", "great", "nice", "lovely", "superb", "fine"))


def test_padding_and_bag_of_words():
    ids, lengths, labels, _ = make_dataset(40, 0)
    assert ids.shape == (40, MAX_LEN) and (ids != PAD).sum(axis=1).tolist() == lengths.tolist()
    counts = bag_of_words(ids)
    assert counts.sum(axis=1).tolist() == lengths.tolist()
    # word order is invisible to counts: reversing the real words gives the same row
    row = ids[0, :lengths[0]]
    rev = np.zeros_like(ids[:1])
    rev[0, :lengths[0]] = row[::-1]
    assert np.array_equal(bag_of_words(rev)[0], counts[0])


def test_lstm_beats_bag_of_words_on_negation():
    tr, te = make_dataset(3000, 0), make_dataset(1500, 1)
    model = train_lstm(*tr[:3], seed=0)
    pred = lstm_predict(model, te[0], te[1])
    lr = LogisticRegression(max_iter=2000, C=10).fit(bag_of_words(tr[0]), tr[2])
    pred_bow = lr.predict(bag_of_words(te[0]))
    neg = te[3] == "negation"
    assert (pred[neg] == te[2][neg]).mean() - (pred_bow[neg] == te[2][neg]).mean() > 0.10
    assert (pred == te[2]).mean() > 0.9


def test_lstm_reproducible():
    tr, te = make_dataset(300, 0), make_dataset(100, 1)
    a = lstm_predict(train_lstm(*tr[:3], epochs=3, seed=5), te[0], te[1])
    b = lstm_predict(train_lstm(*tr[:3], epochs=3, seed=5), te[0], te[1])
    assert np.array_equal(a, b)
