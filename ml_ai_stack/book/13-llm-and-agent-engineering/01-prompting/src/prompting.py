"""Prompt evaluation tools and a fake chat model for chapter 13.1 (Prompting).

`FakeTriageModel` is a STAND-IN for a real chat LLM. It is a deterministic,
rule-based ticket classifier that takes the same input as a chat API (a list of
{"role", "content"} messages) and returns a string. Its behaviours are built in
on purpose and imitate effects reported for real models:

- without a list of allowed labels it answers in free text;
- without a format instruction it wraps the label in a chatty sentence;
- few-shot examples (earlier user/assistant pairs) teach it new words;
- when the input gives no evidence it falls back on a bias: the first label
  listed (zero-shot) or the label of the most recent example (few-shot);
- borderline items flip depending on the exact wording of the instructions.

None of its numbers say anything about a real model. The evaluation method does.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Callable

Message = dict[str, str]
LABELS = ("billing", "technical", "account", "shipping")

# What the fake model "knows" before it sees any example.
BASE_LEXICON = {
    "billing": {"charge", "charged", "refund", "payment", "price", "paid"},
    "technical": {"crash", "crashes", "error", "bug", "slow", "broken"},
    "account": {"password", "login", "username", "profile", "sign"},
    "shipping": {"delivery", "package", "shipped", "tracking", "arrived"},
}

STOPWORDS = set(
    "a an the my i me is are was it to of on in at for and or but this that with "
    "after why does do how can you your not no have has be been too again still "
    "from what when got there so please just we our us any its am will would could "
    "should as by if then up out".split()
)

FREE_TEXT = {
    "billing": "This looks like a payment problem.",
    "technical": "It sounds like the software is misbehaving.",
    "account": "The customer has trouble getting into their profile.",
    "shipping": "This is about an order that has not reached the customer.",
}

TICKET_TAG = re.compile(r"<ticket>(.*?)</ticket>", re.S)


def words(text: str) -> list[str]:
    """Lowercase word tokens."""
    return re.findall(r"[a-z0-9']+", text.lower())


def content_words(text: str) -> set[str]:
    """Word tokens without stopwords."""
    return {w for w in words(text) if w not in STOPWORDS}


def split_input(content: str) -> tuple[str, str]:
    """Return (instructions, input) of one user message.

    The input is the text inside <ticket>...</ticket> if present, otherwise the
    last non-empty line. Everything else counts as instructions.
    """
    m = TICKET_TAG.search(content)
    if m:
        return content[:m.start()] + content[m.end():], m.group(1).strip()
    lines = [ln for ln in content.strip().splitlines() if ln.strip()]
    if not lines:
        return "", ""
    return "\n".join(lines[:-1]), lines[-1].strip()


def unit_hash(text: str) -> float:
    """A deterministic pseudo-random number in [0, 1) derived from text."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2**32


@dataclass
class FakeTriageModel:
    """Deterministic stand-in for a chat LLM that triages support tickets.

    Call it like a chat API: `model(messages) -> str`.
    """

    flip_rate: float = 0.10  # chance that a borderline item flips with the wording
    calls: int = field(default=0, init=False)

    def __call__(self, messages: list[Message]) -> str:
        self.calls += 1
        system = " ".join(m["content"] for m in messages if m["role"] == "system")
        dialog = [m for m in messages if m["role"] != "system"]
        if not dialog or dialog[-1]["role"] != "user":
            raise ValueError("the last message must come from the user")

        # Earlier user -> assistant pairs are few-shot examples.
        examples = []
        for a, b in zip(dialog[:-1], dialog[1:-1] + [dialog[-1]]):
            if a["role"] == "user" and b["role"] == "assistant":
                examples.append((split_input(a["content"])[1], b["content"].strip().lower()))
        rest, ticket = split_input(dialog[-1]["content"])
        instructions = system + "\n" + rest
        low = instructions.lower()

        allowed = sorted((lab for lab in LABELS if re.search(rf"\b{lab}\b", low)),
                         key=lambda lab: low.index(lab))
        label = self._decide(ticket, examples, allowed or list(LABELS), instructions)

        if not allowed:
            return FREE_TEXT[label]
        if "step by step" in low:
            hits = sorted(content_words(ticket) & self._vocab(examples)[label])
            why = f"it mentions {', '.join(repr(h) for h in hits)}" if hits else "no word decides it"
            return f"Reasoning: {why}, so the best label is {label}.\nAnswer: {label}"
        if re.search(r"\bonly\b", low) and re.search(r"\blabel\b", low):
            return label
        return f"Sure! This ticket is about {label.capitalize()}."

    @staticmethod
    def _vocab(examples: list[tuple[str, str]]) -> dict[str, set[str]]:
        vocab = {lab: set(ws) for lab, ws in BASE_LEXICON.items()}
        for text, lab in examples:
            if lab in vocab:
                vocab[lab] |= content_words(text)
        return vocab

    def _decide(self, ticket, examples, allowed, instructions) -> str:
        vocab = self._vocab(examples)
        toks = content_words(ticket)
        votes = {lab: len(toks & vocab[lab]) for lab in allowed}
        ranked = sorted(allowed, key=lambda lab: -votes[lab])  # stable: ties keep list order
        best, second = ranked[0], ranked[1] if len(ranked) > 1 else ranked[0]
        if votes[best] == 0:
            # No evidence: recency bias with examples, first-listed bias without.
            recent = [lab for _, lab in examples if lab in allowed]
            return recent[-1] if recent else allowed[0]
        borderline = votes[best] - votes[second] <= 1
        if borderline and unit_hash(instructions + "|" + ticket) < self.flip_rate:
            return second
        return best


# ---------------------------------------------------------------- evaluation

def parse_strict(text: str, labels=LABELS) -> str | None:
    """The reply must be exactly one label (case and spaces ignored)."""
    t = text.strip().lower()
    return t if t in labels else None


def parse_lenient(text: str, labels=LABELS) -> str | None:
    """Take an 'Answer: x' line if there is one, else a single label mentioned anywhere."""
    m = re.search(r"answer:\s*([a-z]+)", text.lower())
    if m and m.group(1) in labels:
        return m.group(1)
    found = {lab for lab in labels if re.search(rf"\b{lab}\b", text.lower())}
    return found.pop() if len(found) == 1 else None


@dataclass
class EvalResult:
    accuracy: float
    parse_rate: float
    correct: list[bool]
    predictions: list[str | None]

    @property
    def n(self) -> int:
        return len(self.correct)


def evaluate(make_messages: Callable[[str], list[Message]], model, items,
             parse: Callable[[str], str | None] = parse_strict) -> EvalResult:
    """Run one prompt over labelled (text, label) items and score it.

    An unparseable reply counts as wrong: downstream code could not use it.
    """
    preds = [parse(model(make_messages(text))) for text, _ in items]
    correct = [p == gold for p, (_, gold) in zip(preds, items)]
    n = len(items)
    return EvalResult(sum(correct) / n, sum(p is not None for p in preds) / n, correct, preds)


Z95 = 1.959963984540054  # standard normal 97.5% quantile


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (95% by default)."""
    if n == 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> tuple[int, int, float]:
    """Exact McNemar test for two prompts scored on the same items.

    Returns (b, c, p): b = items only A got right, c = items only B got right,
    p = two-sided binomial p-value of b against Binomial(b + c, 1/2).
    """
    if len(a_correct) != len(b_correct):
        raise ValueError("both prompts must be scored on the same items")
    b = sum(x and not y for x, y in zip(a_correct, b_correct))
    c = sum(y and not x for x, y in zip(a_correct, b_correct))
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return b, c, min(1.0, 2 * tail)


# ---------------------------------------------------------------- the data

# (text, label). Hand-written, fictional support tickets.
TICKETS = [
    ("I was charged twice for the same order.", "billing"),
    ("Please refund the extra payment I made yesterday.", "billing"),
    ("The price at checkout was higher than advertised.", "billing"),
    ("I paid but the receipt says pending.", "billing"),
    ("Can I get a refund for the annual plan?", "billing"),
    ("My invoice lists a fee I never agreed to.", "billing"),
    ("How do I cancel my subscription before it renews?", "billing"),
    ("The subscription fees doubled this month.", "billing"),
    ("Send me a corrected invoice for March.", "billing"),
    ("Is there a discount for students?", "billing"),
    ("Your card system took money from me without asking.", "billing"),
    ("I want my money back.", "billing"),
    ("The coupon code did not reduce the total.", "billing"),
    ("I was charged after I cancelled.", "billing"),
    ("Which payment methods do you accept?", "billing"),
    ("The app crashes when I open settings.", "technical"),
    ("I get an error 500 on the dashboard.", "technical"),
    ("Pages are very slow since this morning.", "technical"),
    ("The export button is broken.", "technical"),
    ("Found a bug in the search filter.", "technical"),
    ("The screen freezes when I scroll.", "technical"),
    ("Stuck on the loading spinner forever.", "technical"),
    ("Since the update, notifications stopped working.", "technical"),
    ("The app shows a blank page on my tablet.", "technical"),
    ("Nothing happens when I press save.", "technical"),
    ("The video keeps buffering and never plays.", "technical"),
    ("Dark mode makes the text unreadable.", "technical"),
    ("Charts do not render in Firefox.", "technical"),
    ("Every report I generate comes out empty.", "technical"),
    ("There is an error when I upload a photo.", "technical"),
    ("I forgot my password.", "account"),
    ("I cannot login with my new phone.", "account"),
    ("How do I change my username?", "account"),
    ("My profile picture will not update.", "account"),
    ("Reset my password please.", "account"),
    ("My account was locked this morning.", "account"),
    ("I want to delete my account.", "account"),
    ("Too many attempts and now I am locked out.", "account"),
    ("Can my team share one account?", "account"),
    ("Add a second email address to my profile.", "account"),
    ("I never received the verification code.", "account"),
    ("Switch the owner of our workspace to Dana.", "account"),
    ("My verification texts never arrive.", "account"),
    ("I am getting logged out every few minutes.", "account"),
    ("Where can I sign out on desktop?", "account"),
    ("Where is my package?", "shipping"),
    ("The delivery is three days late.", "shipping"),
    ("My order shipped but tracking has not changed.", "shipping"),
    ("The box arrived damaged.", "shipping"),
    ("Can I change the delivery date?", "shipping"),
    ("The courier never showed up.", "shipping"),
    ("My parcel went to the wrong address.", "shipping"),
    ("Update the address on my order before it leaves.", "shipping"),
    ("The courier says the parcel was returned.", "shipping"),
    ("It has been two weeks and nothing came.", "shipping"),
    ("Do you send orders to Canada?", "shipping"),
    ("Half of the items were missing from the box.", "shipping"),
    ("Can I pick it up from the store instead?", "shipping"),
    ("How long does international shipping take?", "shipping"),
    ("My tracking number does not work.", "shipping"),
]

DEV = [t for i, t in enumerate(TICKETS) if i % 3 == 0]   # 20 items: for iterating on prompts
TEST = [t for i, t in enumerate(TICKETS) if i % 3 != 0]  # 40 items: touched once, at the end

# Few-shot examples. Not part of DEV or TEST.
EXAMPLES = [
    ("Why does my invoice show two subscription fees this month?", "billing"),
    ("The app freezes on the loading screen after the update.", "technical"),
    ("My account got locked after too many attempts.", "account"),
    ("The courier left my parcel at the wrong address.", "shipping"),
]
