"""User feedback for AI applications: signals from conversations, how to ask, and the biases of what users say
(chapter 13.19). Conversations come from a simulator in which a hidden quality level drives user behaviour."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ================================================================== simulator

CORRECTIONS = ["No, I meant the second invoice.", "That's not what I asked.", "Actually, I wanted the monthly plan.", "Nope, the other one."]
COMPLAINTS = {"repetition": "You keep repeating yourself.", "wrong": "This is wrong, the date is different.",
              "length": "Too long, just give me the answer.", "tone": "Please stop being so rude."}
NEUTRAL = ["Can you check my last order?", "What is the refund window?", "And for the annual plan?", "Ok, and shipping costs?", "Show me the invoice."]
PRAISE = ["Thanks, that works.", "Great, perfect.", "Thank you, very helpful.", "Awesome, exactly what I needed."]


@dataclass
class Conversation:
    quality: float                                 # hidden: 0 bad ... 1 good
    user_messages: list[str] = field(default_factory=list)
    regenerations: int = 0
    edited: bool = False
    ended_early: bool = False
    thumbs: int = 0                                # +1, -1 or 0 (no thumbs given)
    stars: int = 0
    first_response: str = ""
    final_response: str = ""
    prompt: str = ""
    length_tokens: int = 0


def simulate_conversation(rng: random.Random, i: int = 0) -> Conversation:
    q = rng.betavariate(2.2, 1.6)
    bad = 1.0 - q
    c = Conversation(quality=q, prompt=f"question {i}")
    n_turns = 1
    while n_turns < 4 and rng.random() < 0.55:                             # follow-up turns, independent of quality
        n_turns += 1
    c.ended_early = rng.random() < 0.5 * bad ** 2 + 0.03                   # unhappy users more often leave after one exchange
    if c.ended_early:
        n_turns = 1
    c.user_messages = [rng.choice(NEUTRAL)]
    for _ in range(n_turns - 1):
        r = rng.random()
        if r < 0.55 * bad:
            c.user_messages.append(rng.choice(CORRECTIONS))
        elif r < 0.55 * bad + 0.30 * bad:
            c.user_messages.append(rng.choice(list(COMPLAINTS.values())))
        else:
            c.user_messages.append(rng.choice(NEUTRAL))
    if rng.random() < 0.5 * q ** 2 + 0.05:
        c.user_messages.append(rng.choice(PRAISE))
    c.regenerations = sum(rng.random() < 0.55 * bad for _ in range(2))
    c.edited = rng.random() < 0.15 * bad
    c.first_response = f"draft answer {i} (a)"
    c.final_response = f"better answer {i} (b)" if (c.regenerations or c.edited) else c.first_response
    p_thumb = 0.008 + 0.16 * (1.0 - q) ** 3 + 0.02 * q ** 3                 # rare, and mostly from annoyed users
    if rng.random() < p_thumb:
        c.thumbs = 1 if rng.random() < q else -1
    c.length_tokens = int(rng.lognormvariate(math.log(200), 0.5))
    return c


def make_conversations(n: int = 4000, seed: int = 0) -> list[Conversation]:
    rng = random.Random(seed)
    return [simulate_conversation(rng, i) for i in range(n)]


# ================================================================== extractors

CORRECTION_RE = re.compile(r"^(no[,.!]|nope|that'?s not|not what i|actually|i meant)", re.IGNORECASE)
COMPLAINT_KEYWORDS = {"repetition": ("repeating", "same thing again"), "wrong": ("wrong", "incorrect", "not right"),
                      "length": ("too long", "shorter", "just give me"), "tone": ("rude", "tone", "polite")}


def count_corrections(user_messages: list[str]) -> int:
    """Messages that open with a correction phrase ('No, I meant...', 'That's not what I asked')."""
    return sum(bool(CORRECTION_RE.search(m.strip())) for m in user_messages)


def complaint_type(message: str) -> str | None:
    low = message.lower()
    for kind, words in COMPLAINT_KEYWORDS.items():
        if any(w in low for w in words):
            return kind
    return None


def stopped_early(conv: Conversation) -> bool:
    """The user left after one exchange without a word of thanks."""
    return len(conv.user_messages) == 1 and not any(w in conv.user_messages[0].lower() for w in ("thank", "great", "perfect"))


SENT_TRAIN = [(m, 0) for m in list(COMPLAINTS.values()) + CORRECTIONS] + [(m, 1) for m in PRAISE] + [(m, 1) for m in ("Good, that is right.", "Nice work, thank you.")] \
    + [(m, 0) for m in ("This is useless.", "Terrible answer.", "I am annoyed.")]


class SentimentClassifier:
    """A bag-of-words logistic regression trained on a few labelled user messages: P(message is positive)."""

    def __init__(self) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2))
        X = self.vec.fit_transform([t for t, _ in SENT_TRAIN])
        self.clf = LogisticRegression(C=10).fit(X, [y for _, y in SENT_TRAIN])
        self._cache: dict[str, float] = {}

    def positive(self, message: str) -> float:
        if message not in self._cache:
            self._cache[message] = float(self.clf.predict_proba(self.vec.transform([message]))[0, 1])
        return self._cache[message]


def last_message_sentiment(conv: Conversation, clf: SentimentClassifier) -> float:
    return clf.positive(conv.user_messages[-1])


def signals(conv: Conversation, clf: SentimentClassifier) -> dict[str, float]:
    """The implicit signals extracted from one conversation."""
    return {"stopped_early": float(stopped_early(conv)), "corrections": float(count_corrections(conv.user_messages)),
            "complaints": float(sum(complaint_type(m) is not None for m in conv.user_messages)),
            "regenerations": float(conv.regenerations), "turns": float(len(conv.user_messages)),
            "last_sentiment": last_message_sentiment(conv, clf), "thumbs": float(conv.thumbs)}


def signal_table(convs: list[Conversation], clf: SentimentClassifier) -> dict[str, dict[str, float]]:
    """For each signal: coverage (share of conversations where it is present) and the correlation with hidden quality."""
    rows = [signals(c, clf) for c in convs]
    q = np.array([c.quality for c in convs])
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        present = (v != 0) if k != "last_sentiment" else (v != 0.5)
        out[k] = {"coverage": float(present.mean()), "corr_with_quality": float(np.corrcoef(v, q)[0, 1])}
    return out


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos[:600] for n in neg[:600]]))


def combine_signals(train: list[Conversation], test: list[Conversation], clf: SentimentClassifier) -> dict[str, float]:
    """Fit a logistic model on `train` (label: quality above 0.5) using all signals, and report its AUROC on `test`
    next to the AUROC of each signal alone."""
    keys = list(signals(train[0], clf))
    rows_tr = [signals(c, clf) for c in train]
    rows_te = [signals(c, clf) for c in test]
    Xtr = np.array([[r[k] for k in keys] for r in rows_tr]); ytr = np.array([int(c.quality > 0.5) for c in train])
    Xte = np.array([[r[k] for k in keys] for r in rows_te]); yte = np.array([int(c.quality > 0.5) for c in test])
    model = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    out = {k: auroc(Xte[:, i], yte) for i, k in enumerate(keys)}
    out = {k: (v if v >= 0.5 else 1 - v) for k, v in out.items()}                    # direction does not matter, strength does
    out["combined"] = auroc(model.predict_proba(Xte)[:, 1], yte)
    return out


def make_preference_pairs(convs: list[Conversation]) -> list[dict[str, str]]:
    """Turn behaviour into preference data for DPO (chapter 12.15): when the user regenerated or edited, the final
    response is preferred over the first one."""
    return [{"prompt": c.prompt, "chosen": c.final_response, "rejected": c.first_response}
            for c in convs if (c.regenerations or c.edited) and c.final_response != c.first_response]


# ================================================================== when to ask

def ask_strategies(convs: list[Conversation], seed: int = 0) -> dict[str, dict[str, float]]:
    """Compare three moments to ask for feedback. At the start (everyone, a low response rate: nothing to judge yet),
    after a detected failure (the implicit detector flags a conversation, with some misses and false alarms), and when the
    model's own confidence is low (confidence is a noisy function of quality). Reports, per 1,000 conversations: prompts
    shown, failures (quality below 0.4) that we hear about, failures heard per 100 prompts, and the share of prompts shown to
    satisfied users (quality above 0.7), the annoyance."""
    rng = random.Random(seed)
    res = {}
    for name in ("at start", "after detected failure", "when confidence is low"):
        shown = heard = annoyed = 0
        for c in convs:
            if name == "at start":
                ask, p_resp = True, 0.08
            elif name == "after detected failure":
                is_fail_signal = (c.quality < 0.4 and rng.random() < 0.7) or (c.quality >= 0.4 and rng.random() < 0.06)
                ask, p_resp = is_fail_signal, 0.45
            else:
                conf = c.quality + rng.gauss(0, 0.25)
                ask, p_resp = conf < 0.35, 0.30
            if not ask:
                continue
            shown += 1
            annoyed += c.quality > 0.7
            heard += (c.quality < 0.4) and rng.random() < p_resp
        k = 1000 / len(convs)
        res[name] = {"prompts": shown * k, "failures_heard": heard * k, "heard_per_100_prompts": 100 * heard / max(shown, 1),
                     "annoyed_share": annoyed / max(shown, 1)}
    return res


# ================================================================== biases

def star_rating(quality: float, rng: random.Random, leniency: float = 0.0) -> int:
    """A 1 to 5 rating: 1 + 4 quality + noise, shifted up by `leniency` stars, clipped and rounded."""
    return int(min(5, max(1, round(1 + 4 * quality + leniency + rng.gauss(0, 0.5)))))


def mean_rating_vs_truth(convs: list[Conversation], leniency: float, seed: int = 0) -> tuple[float, float, float]:
    """(mean stars, the stars an unbiased rater would give on average, share of 5-star ratings)."""
    rng = random.Random(seed)
    stars = [star_rating(c.quality, rng, leniency) for c in convs]
    return float(np.mean(stars)), float(np.mean([1 + 4 * c.quality for c in convs])), float(np.mean([s == 5 for s in stars]))


def side_by_side(better_prob: float, n: int, position_bias: float, randomise: bool, seed: int = 0) -> float:
    """Estimated win rate of model A over model B from side-by-side votes. In truth A wins `better_prob` of the time
    when position does not matter. Voters add `position_bias` to the chance of choosing the answer in the left slot.
    Without randomisation A is always on the right; with it, A is on either side half the time."""
    rng = random.Random(seed)
    wins = 0
    for _ in range(n):
        a_left = randomise and rng.random() < 0.5
        p_a = better_prob + (position_bias if a_left else -position_bias)
        wins += rng.random() < min(1.0, max(0.0, p_a))
    return wins / n


def length_bias_fit(n: int = 4000, length_effect: float = 1.2, seed: int = 0) -> dict[str, float]:
    """Pairwise votes where the preference depends on quality difference and on length difference (log scale). Fit a logistic
    regression of 'first answer chosen' on the two differences; the length coefficient shows how much length alone sways
    voters even when quality is controlled."""
    rng = np.random.default_rng(seed)
    dq = rng.normal(0, 1, n)
    dl = rng.normal(0, 0.8, n)
    p = 1 / (1 + np.exp(-(1.2 * dq + length_effect * dl)))
    y = (rng.random(n) < p).astype(int)
    fit = LogisticRegression(C=100).fit(np.c_[dq, dl], y)
    equal = np.abs(dq) < 0.1
    return {"quality_coef": float(fit.coef_[0, 0]), "length_coef": float(fit.coef_[0, 1]),
            "longer_wins_when_equal_quality": float(y[equal & (dl > 0)].mean())}
