"""Context budgeting, summary memory and retrieval memory for chapter 13.8.

Everything here is deterministic and runs offline. Two parts are STAND-INS for
a language model and are labelled as such:

- `ExtractiveSummarizer` replaces the LLM call that writes a summary. It keeps
  sentences that match a few hand-written fact patterns. A real summarizer is
  more flexible and also less predictable (it can drop or invent details).
- `FakeMemoryReader` replaces the LLM that answers from the context. It
  returns the user sentence that shares the most content words with the
  question, and on ties the most recent one.

Token counts use the rule of thumb of about 4 characters per token plus a small
per-message overhead (an assumption of this chapter; real chat formats differ).
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

import numpy as np

Message = dict[str, str]
MESSAGE_OVERHEAD = 4        # assumed tokens per message for role markers and separators


def count_tokens(text: str) -> int:
    """About 4 characters per token for English text."""
    return math.ceil(len(text) / 4)


def message_tokens(message: Message) -> int:
    return count_tokens(message["content"]) + MESSAGE_OVERHEAD


def messages_tokens(messages: list[Message]) -> int:
    return sum(message_tokens(m) for m in messages)


# ------------------------------------------------------------------ budgets

@dataclass(frozen=True)
class ContextBudget:
    """How a context window is divided.

    window: the model's context limit; reserve_output: tokens kept free for the
    reply; fixed: system prompt and tool definitions, resent on every call.
    """

    window: int
    reserve_output: int
    fixed: int

    @property
    def available(self) -> int:
        """Tokens left for history, retrieved memory and the new question."""
        left = self.window - self.reserve_output - self.fixed
        if left <= 0:
            raise ValueError("the fixed parts and the output reserve fill the whole window")
        return left

    def split(self, retrieved_share: float) -> tuple[int, int]:
        """(history tokens, retrieved tokens) when a share of the space is kept for retrieval."""
        if not 0 <= retrieved_share <= 1:
            raise ValueError("retrieved_share must be between 0 and 1")
        retrieved = int(self.available * retrieved_share)
        return self.available - retrieved, retrieved


@dataclass(frozen=True)
class Turn:
    role: str            # "user" or "assistant"
    text: str
    index: int           # position in the conversation, 0-based

    def as_message(self) -> Message:
        return {"role": self.role, "content": self.text}

    @property
    def tokens(self) -> int:
        return count_tokens(self.text) + MESSAGE_OVERHEAD


def sliding_window(turns: list[Turn], budget_tokens: int) -> list[Turn]:
    """The longest suffix of `turns` that fits in the budget (first in, first out)."""
    kept: list[Turn] = []
    used = 0
    for turn in reversed(turns):
        if used + turn.tokens > budget_tokens:
            break
        kept.append(turn)
        used += turn.tokens
    return kept[::-1]


def order_for_attention(items_by_relevance: list) -> list:
    """Put the most relevant items at the start and end, the least relevant in the middle.

    Input is sorted best first. Models tend to use the start and end of a long
    context better than its middle (Liu et al. 2024).
    """
    front, back = [], []
    for i, item in enumerate(items_by_relevance):
        (front if i % 2 == 0 else back).append(item)
    return front + back[::-1]


# ------------------------------------------------------------------ text helpers

STOP = frozenset("""a an and are am as at be by did do does for from how i in is it me my of on or so that the
their there this to was we what when where which who why with you your""".split())


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 1 and w not in STOP}


FACT = re.compile(r"\b(my [\w' ]+? is|i am|i prefer)\b", re.I)
SLOT = re.compile(r"\bmy ([\w' ]+?) is\b", re.I)


def fact_slot(sentence: str) -> str:
    """The thing a fact is about: 'budget' for 'My budget is 500 dollars.'; else the whole sentence."""
    m = SLOT.search(sentence)
    return m.group(1).lower() if m else sentence.lower()


# ------------------------------------------------------------------ summary memory

class ExtractiveSummarizer:
    """STAND-IN for an LLM summarizer: keeps user sentences that state a fact.

    A newer statement about the same slot replaces the older one. When the
    summary is over `max_tokens`, the oldest facts are dropped first.
    """

    def __init__(self, max_tokens: int = 100):
        self.max_tokens = max_tokens
        self.calls = 0

    def summarize(self, previous: str, turns: list[Turn]) -> str:
        self.calls += 1
        facts: dict[str, str] = {}
        for line in previous.splitlines():
            if line.startswith("- "):
                facts[fact_slot(line[2:])] = line[2:]
        for turn in turns:
            if turn.role != "user":
                continue
            for s in sentences(turn.text):
                if FACT.search(s):
                    facts.pop(fact_slot(s), None)          # re-insert at the end: newest last
                    facts[fact_slot(s)] = s
        lines = list(facts.values())
        while lines and count_tokens(self._render(lines)) > self.max_tokens:
            lines.pop(0)
        return self._render(lines)

    @staticmethod
    def _render(lines: list[str]) -> str:
        return "Summary of the earlier conversation:\n" + "\n".join(f"- {s}" for s in lines) if lines else ""


class RollingSummaryMemory:
    """Keep recent turns verbatim; fold the oldest half into a summary when they exceed the budget."""

    def __init__(self, summarizer: ExtractiveSummarizer, recent_tokens: int):
        self.summarizer = summarizer
        self.recent_tokens = recent_tokens
        self.summary = ""
        self.recent: list[Turn] = []

    def add(self, turn: Turn) -> None:
        self.recent.append(turn)
        if sum(t.tokens for t in self.recent) > self.recent_tokens and len(self.recent) > 1:
            cut = max(1, len(self.recent) // 2)
            self.summary = self.summarizer.summarize(self.summary, self.recent[:cut])
            self.recent = self.recent[cut:]


# ------------------------------------------------------------------ retrieval memory

def tfidf_vectors(texts: list[str], query: str) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalised TF-IDF rows for `texts` and for `query`, with scikit-learn's default definition:
    raw term counts, idf = ln((1 + n) / (1 + df)) + 1, tokens of two or more word characters."""
    token = re.compile(r"(?u)\b\w\w+\b")
    docs = [token.findall(t.lower()) for t in texts]
    vocab = sorted({w for d in docs for w in d})
    index = {w: i for i, w in enumerate(vocab)}
    n = len(docs)
    df = np.zeros(len(vocab))
    for d in docs:
        for w in set(d):
            df[index[w]] += 1
    idf = np.log((1 + n) / (1 + df)) + 1

    def encode(words: list[str]) -> np.ndarray:
        v = np.zeros(len(vocab))
        for w in words:
            if w in index:
                v[index[w]] += 1
        v *= idf
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    return np.array([encode(d) for d in docs]).reshape(n, len(vocab)), encode(token.findall(query.lower()))


@dataclass
class MemoryItem:
    text: str
    step: int            # when it was stored (a turn counter)
    importance: float    # 0 to 1


def rate_importance(text: str) -> float:
    """STAND-IN for an LLM that rates how important a memory is (Park et al. asked the model for 1 to 10)."""
    return 0.9 if FACT.search(text) else 0.2


def _minmax(x: np.ndarray) -> np.ndarray:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


class MemoryStore:
    """Long-term memory outside the context window, searched per question.

    score = w_rel * relevance + w_rec * recency + w_imp * importance, each part min-max scaled to [0, 1]
    over the stored items (the scoring of Park et al. 2023). relevance is TF-IDF cosine, recency is
    decay ** (now - step), importance comes from `rate_importance`.
    """

    def __init__(self, decay: float = 0.99):
        self.decay = decay
        self.items: list[MemoryItem] = []

    def add(self, text: str, step: int, importance: float | None = None) -> None:
        self.items.append(MemoryItem(text, step, rate_importance(text) if importance is None else importance))

    def relevance(self, query: str) -> np.ndarray:
        if not self.items:
            return np.zeros(0)
        docs, q = tfidf_vectors([i.text for i in self.items], query)
        return docs @ q

    def search(self, query: str, k: int, now: int, w_rel: float = 1.0, w_rec: float = 1.0,
               w_imp: float = 1.0) -> list[tuple[MemoryItem, float]]:
        if not self.items:
            return []
        rel = _minmax(self.relevance(query))
        rec = _minmax(np.array([self.decay ** (now - i.step) for i in self.items]))
        imp = _minmax(np.array([i.importance for i in self.items]))
        score = w_rel * rel + w_rec * rec + w_imp * imp
        order = np.argsort(-score, kind="stable")[:k]
        return [(self.items[i], float(score[i])) for i in order]


# ------------------------------------------------------------------ offloading large tool results

class ArtifactStore:
    """Keeps big tool outputs outside the context; the model gets a handle and a preview."""

    def __init__(self):
        self.blobs: dict[str, str] = {}

    def put(self, text: str) -> str:
        handle = f"art_{len(self.blobs) + 1}"
        self.blobs[handle] = text
        return handle

    def read(self, handle: str, start: int = 0, length: int = 500) -> str:
        if handle not in self.blobs:
            return f"Error: unknown handle '{handle}'"
        return self.blobs[handle][start:start + length]


def offload(observation: str, store: ArtifactStore, max_chars: int = 300, preview_chars: int = 120) -> str:
    """Return the observation unchanged when short; otherwise store it and return a preview and a handle."""
    if len(observation) <= max_chars:
        return observation
    handle = store.put(observation)
    return (f"{observation[:preview_chars]} ...[{len(observation)} characters stored as {handle}; "
            f"read more with read_artifact(handle, start, length)]")


# ------------------------------------------------------------------ scratchpad

class Scratchpad:
    """A small notes area the agent writes to and the loop re-inserts into every prompt.

    Notes live outside the message history, so trimming or summarising the history cannot
    delete them. Writing a key again replaces its value. When the rendered notes exceed
    `max_tokens`, the oldest notes are dropped first and returned so the caller can see what was lost.
    """

    def __init__(self, max_tokens: int = 120):
        self.max_tokens = max_tokens
        self.notes: dict[str, str] = {}

    def write(self, key: str, value: str) -> list[str]:
        """Store a note; return the keys that were evicted to stay within the budget."""
        self.notes.pop(key, None)                    # re-insert at the end: newest last
        self.notes[key] = value
        evicted: list[str] = []
        while len(self.notes) > 1 and count_tokens(self.render()) > self.max_tokens:
            oldest = next(iter(self.notes))
            del self.notes[oldest]
            evicted.append(oldest)
        return evicted

    def render(self) -> str:
        if not self.notes:
            return ""
        return "Notes so far:\n" + "\n".join(f"- {k}: {v}" for k, v in self.notes.items())


# ------------------------------------------------------------------ a synthetic conversation

FILLER = [
    "The weather looks cloudy today.", "I watched a documentary about bridges yesterday.",
    "The coffee machine at work is broken again.", "I started learning to juggle.",
    "There is a farmers market near the station.", "The laptop fan is loud this week.",
    "I need to repot the tall plant.", "The bus was late this morning.",
    "I painted the hallway a pale green.", "The neighbours are building a shed.",
    "I read two chapters of a novel on the train.", "It rained all weekend.",
    "The new bakery sells excellent rye bread.", "I cleaned out the garage on Saturday.",
    "The film last night ran very long.", "My phone battery drains quickly.",
    "A friend lent me a board game.", "I walked along the river this evening.",
    "The printer jammed during the meeting.", "I tried a new pasta recipe.",
    "The city is quiet in the morning.", "I found an old photo album.",
    "The garden needs watering.", "I fixed the squeaky door.",
]
REPLIES = ["Got it.", "Sounds good.", "I see.", "Thanks for telling me.", "Understood.", "Okay."]

FACTS = [
    "My budget is 500 dollars.",
    "I am allergic to peanuts.",
    "Last May I took a trip to Lisbon.",
    "My sister's name is Marta.",
    "I prefer window seats on flights.",
]
BUDGET_UPDATE = "Actually, my budget is now 300 dollars."
QUESTIONS = [                     # (question, text the answer must contain)
    ("What is my budget?", "300"),
    ("What am I allergic to?", "peanuts"),
    ("Where did I take a trip last May?", "Lisbon"),
    ("What is my sister's name?", "Marta"),
    ("Which seats do I prefer on flights?", "window"),
]


def make_conversation(n_exchanges: int = 40, seed: int = 0, update_at: int = 20) -> list[Turn]:
    """Exchanges of (user, assistant). The five facts come in exchanges 0 to 4, the budget changes at `update_at`."""
    rng = random.Random(seed)
    turns: list[Turn] = []
    for e in range(n_exchanges):
        if e < len(FACTS):
            user = FACTS[e]
        elif e == update_at:
            user = BUDGET_UPDATE
        else:
            user = rng.choice(FILLER)
        turns.append(Turn("user", user, len(turns)))
        turns.append(Turn("assistant", rng.choice(REPLIES), len(turns)))
    return turns


# ------------------------------------------------------------------ the fake reader and the strategies

class FakeMemoryReader:
    """STAND-IN for an LLM answering from its context. Not a language model.

    It looks at every user sentence in the context (and every '- ' line of a memory block), and
    returns the one sharing the most content words with the last user message; ties go to the
    latest. With no overlap it says it does not know.
    """

    def __call__(self, messages: list[Message]) -> str:
        question = messages[-1]["content"]
        q = content_words(question)
        best, best_overlap = "I do not know.", 0
        for m in messages[:-1]:
            if m["role"] == "user":
                candidates = sentences(m["content"])
            elif m["role"] == "system":
                candidates = [line[2:] for line in m["content"].splitlines() if line.startswith("- ")]
            else:
                continue
            for s in candidates:
                overlap = len(q & content_words(s))
                if overlap > 0 and overlap >= best_overlap:
                    best, best_overlap = s, overlap
        return best


SYSTEM_PROMPT = "You are a helpful assistant. Use what the user told you earlier."


def build_messages(system: str, summary: str, memories: list[MemoryItem], recent: list[Turn],
                   question: str) -> list[Message]:
    """Summary and retrieved memories go in the system message, recent turns follow, then the question."""
    parts = [system]
    if summary:
        parts.append(summary)
    if memories:
        parts.append("Relevant things remembered:\n" + "\n".join(f"- {m.text}" for m in memories))
    msgs: list[Message] = [{"role": "system", "content": "\n\n".join(parts)}]
    msgs += [t.as_message() for t in recent]
    msgs.append({"role": "user", "content": question})
    return msgs


def retrieve_within(store: MemoryStore, question: str, now: int, token_cap: int, k: int = 5,
                    **weights) -> list[MemoryItem]:
    """Top-k memories by score that fit in token_cap, shown oldest first."""
    chosen, used = [], 0
    for item, _ in store.search(question, k, now, **weights):
        cost = count_tokens(item.text) + 2
        if used + cost <= token_cap:
            chosen.append(item)
            used += cost
    return sorted(chosen, key=lambda m: m.step)


def context_for(strategy: str, turns: list[Turn], question: str, history_tokens: int = 300,
                weights: dict | None = None) -> list[Message]:
    """Build the messages a model would see under one memory strategy and a history budget in tokens.

    last_n: newest turns that fit. summary: rolling summary plus recent turns. retrieval: top memories
    plus recent turns. hybrid: all three, with the budget split between them.
    """
    now = len(turns)
    summary_cap, retrieved_cap = {"last_n": (0, 0), "summary": (100, 0), "retrieval": (0, 100),
                                  "hybrid": (80, 80)}[strategy]
    recent_cap = history_tokens - summary_cap - retrieved_cap
    summary, memories, recent = "", [], []
    if summary_cap:
        mem = RollingSummaryMemory(ExtractiveSummarizer(summary_cap), recent_cap)
        for t in turns:
            mem.add(t)
        summary, recent = mem.summary, mem.recent
    else:
        recent = sliding_window(turns, recent_cap)
    if retrieved_cap:
        store = MemoryStore()
        for t in turns:
            if t.role == "user":
                store.add(t.text, t.index)
        visible = {t.text for t in recent} | {line[2:] for line in summary.splitlines() if line.startswith("- ")}
        visible_slots = {fact_slot(v) for v in visible}      # the summary holds the newest value of a slot
        memories = [m for m in retrieve_within(store, question, now, retrieved_cap, **(weights or {}))
                    if m.text not in visible and fact_slot(m.text) not in visible_slots]
    return build_messages(SYSTEM_PROMPT, summary, memories, recent, question)


def evaluate_strategy(strategy: str, turns: list[Turn], questions=QUESTIONS, history_tokens: int = 300,
                      reader=None, weights: dict | None = None) -> tuple[float, float]:
    """(accuracy, mean context tokens) over the questions."""
    reader = reader or FakeMemoryReader()
    hits, tokens = 0, 0
    for q, gold in questions:
        messages = context_for(strategy, turns, q, history_tokens, weights)
        hits += gold.lower() in reader(messages).lower()
        tokens += messages_tokens(messages)
    return hits / len(questions), tokens / len(questions)
