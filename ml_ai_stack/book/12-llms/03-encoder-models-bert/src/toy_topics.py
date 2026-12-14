"""A small synthetic language with topics and synonyms, used in chapters 12.3 to 12.6.

Four topics (food, sport, weather, music). Every content word has exactly one
synonym, and the two members of each pair are used in the same contexts. That
gives tasks with known answers:

- masked-word prediction (12.3): is the hidden word one of the topic's words?
- topic classification on words never seen with a label (12.4): side "a" of each
  synonym pair is used for labelled training, side "b" only for testing
- paraphrase retrieval (12.5): a sentence and its all-synonyms rewrite share no
  content word
- topic discovery (12.6): documents are groups of sentences from one topic
"""
from __future__ import annotations

import random

# (side a, side b) synonym pairs per topic and part of speech.
TOPICS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "food": {
        "noun": [("bread", "loaf"), ("soup", "broth"), ("cake", "pastry"), ("meal", "dinner"),
                 ("cook", "chef"), ("pan", "pot")],
        "verb": [("cooks", "prepares"), ("eats", "devours"), ("slices", "cuts"), ("boils", "simmers")],
        "adj": [("tasty", "delicious"), ("hot", "warm"), ("fresh", "crisp")],
    },
    "sport": {
        "noun": [("team", "squad"), ("coach", "trainer"), ("match", "game"), ("player", "athlete"),
                 ("stadium", "arena"), ("prize", "trophy")],
        "verb": [("wins", "triumphs"), ("kicks", "boots"), ("throws", "tosses"), ("trains", "practises")],
        "adj": [("fast", "quick"), ("strong", "powerful"), ("skilled", "talented")],
    },
    "weather": {
        "noun": [("storm", "tempest"), ("rain", "shower"), ("wind", "gale"), ("fog", "mist"),
                 ("sky", "heavens"), ("forecast", "prediction")],
        "verb": [("falls", "drops"), ("blows", "gusts"), ("freezes", "chills"), ("clears", "brightens")],
        "adj": [("cold", "chilly"), ("wet", "damp"), ("dark", "gloomy")],
    },
    "music": {
        "noun": [("song", "tune"), ("singer", "vocalist"), ("band", "group"), ("concert", "gig"),
                 ("album", "record"), ("piano", "keyboard")],
        "verb": [("plays", "performs"), ("sings", "chants"), ("writes", "composes"), ("records", "tapes")],
        "adj": [("loud", "noisy"), ("soft", "quiet"), ("catchy", "memorable")],
    },
}
TOPIC_NAMES = list(TOPICS)
FILLERS = ["today", "again", "often", "now", "here", "slowly"]
FUNCTION_WORDS = ["the", "and", "with", "near"]

SYNONYM: dict[str, str] = {}
WORD_TOPIC: dict[str, str] = {}
SIDE: dict[str, str] = {}
for _topic, _parts in TOPICS.items():
    for _pairs in _parts.values():
        for _a, _b in _pairs:
            SYNONYM[_a], SYNONYM[_b] = _b, _a
            WORD_TOPIC[_a] = WORD_TOPIC[_b] = _topic
            SIDE[_a], SIDE[_b] = "a", "b"
CONTENT_WORDS = sorted(SYNONYM)
ALL_WORDS = sorted(set(CONTENT_WORDS) | set(FILLERS) | set(FUNCTION_WORDS))


def _pick(rng: random.Random, topic: str, pos: str, side: str | None) -> str:
    a, b = rng.choice(TOPICS[topic][pos])
    if side == "a":
        return a
    if side == "b":
        return b
    return rng.choice((a, b))


def sentence(rng: random.Random, topic: str, side: str | None = None) -> list[str]:
    """One sentence about `topic`, e.g. 'the hot soup boils near the pan today'.

    side='a' or 'b' restricts content words to that side of the synonym pairs;
    None mixes both freely (the unlabelled pretraining corpus).
    """
    w = lambda pos: _pick(rng, topic, pos, side)  # noqa: E731
    form = rng.randrange(3)
    if form == 0:
        words = ["the", w("adj"), w("noun"), w("verb"), "the", w("noun")]
    elif form == 1:
        words = ["the", w("noun"), w("verb"), rng.choice(["with", "near"]), "the", w("adj"), w("noun")]
    else:
        words = ["the", w("noun"), "and", "the", w("noun"), w("verb")]
    if rng.random() < 0.5:
        words.append(rng.choice(FILLERS))
    return words


def corpus(n: int, seed: int = 0, side: str | None = None) -> tuple[list[list[str]], list[int]]:
    """n sentences with uniformly random topics. Returns (sentences, topic ids)."""
    rng = random.Random(seed)
    sents, labels = [], []
    for _ in range(n):
        t = rng.randrange(len(TOPIC_NAMES))
        sents.append(sentence(rng, TOPIC_NAMES[t], side))
        labels.append(t)
    return sents, labels


def paraphrase(words: list[str]) -> list[str]:
    """Replace every content word by its synonym; keeps word order and function words."""
    return [SYNONYM.get(w, w) for w in words]


class WordVocab:
    """Word-level vocabulary with BERT-style special tokens."""

    SPECIALS = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]

    def __init__(self, words: list[str] = ALL_WORDS):
        self.itos = self.SPECIALS + sorted(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.cls, self.sep, self.mask, self.unk = range(5)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, words: list[str], max_len: int) -> list[int]:
        """[CLS] w1 ... wn [SEP], then [PAD] up to max_len (truncating if needed)."""
        ids = [self.cls] + [self.stoi.get(w, self.unk) for w in words][:max_len - 2] + [self.sep]
        return ids + [self.pad] * (max_len - len(ids))

    def decode(self, ids) -> list[str]:
        return [self.itos[int(i)] for i in ids]
