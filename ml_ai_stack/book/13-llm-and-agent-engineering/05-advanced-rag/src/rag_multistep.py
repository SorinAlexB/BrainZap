"""Multi-query, multi-hop and routed retrieval (chapter 13.5, Step 7).

The query decomposer, the entity extractor and the router are rule-based stand-ins for the LLM calls
that real systems use. The retrieval, the fusion and the metrics around them are the real thing.
"""
from __future__ import annotations

import re

import numpy as np

from advanced_rag import BM25, Chunk, normalize, reciprocal_rank_fusion

# --------------------------------------------------------------------------- (a) multi-query

QUESTION_WORDS = {"what", "when", "how", "where", "which", "who", "are", "is", "do", "does", "can"}
CHITCHAT = re.compile(r"^(hi|hello|hey|thanks|thank you|good (morning|evening)|bye)\b", re.I)
ARITHMETIC = re.compile(r"^\s*(what is|calculate)?\s*[\d.\s+\-*/x()]+\??\s*$", re.I)

# (compound question, gold phrases that must all be in the retrieved context)
COMPOUND = [
    ("What are the opening hours of the lost property office at Central Station and what does a monthly pass cost?", ["10 am to 6 pm", "$82"]),
    ("What compensation do I get when my train is more than 30 minutes late and how long is a day pass valid?", ["credit equal to a single fare", "24 hours"]),
    ("How many bikes fit on the front rack of a bus and how much is the maximum fare if I forget to tap off?", ["two bikes", "$7.80"]),
    ("Do I need a muzzle for a dog on a train and how often do night buses run on other nights?", ["muzzle is not required", "every 40 minutes"]),
    ("How much is the handling fee to collect lost property and what discount do students get?", ["$5", "50%"]),
    ("How long is a day pass valid and how long is lost property kept?", ["24 hours", "30 days"]),
    ("How many stations have step-free access and how much is a weekly pass?", ["41 of 48", "$24"]),
    ("Are e-scooters allowed on buses and how long do I have to claim delay compensation in the app?", ["e-scooters are not allowed", "7 days"]),
]


def decompose(question: str) -> list[str]:
    """Split a compound question at 'and' when what follows is a new question or a short noun phrase.
    A short tail ('a monthly pass') borrows the head of the first part. Returns [question] if nothing splits."""
    q = question.strip().rstrip("?")
    for m in re.finditer(r"\sand\s", q):
        head, tail = q[:m.start()], q[m.end():]
        first = tail.split()[0].lower() if tail.split() else ""
        n_tail = len(tail.split())
        if first in QUESTION_WORDS or n_tail <= 3:
            if first in QUESTION_WORDS:
                return [head + "?", tail[0].upper() + tail[1:] + "?"]
            words = head.split()
            return [head + "?", " ".join(words[:-n_tail] + tail.split()) + "?"]
    return [question]


def route_needs_retrieval(question: str) -> bool:
    """False for chit-chat and plain arithmetic, which a model answers without looking anything up."""
    return not (CHITCHAT.match(question.strip()) or (ARITHMETIC.match(question) and re.search(r"\d", question)))


def multi_query_retrieve(index: BM25, question: str, budget: int = 4, per_query: int = 4) -> list[int]:
    """Retrieve for every sub-query, fuse the rankings with RRF, return `budget` chunk ids."""
    if not route_needs_retrieval(question):
        return []
    subs = decompose(question)
    if len(subs) == 1:
        return index.rank(question)[:budget]
    return reciprocal_rank_fusion([index.rank(s)[:per_query] for s in subs])[:budget] if False else \
        _fuse_partial([index.rank(s)[:per_query] for s in subs])[:budget]


def _fuse_partial(rankings: list[list[int]], k: int = 60) -> list[int]:
    """RRF over rankings that list only their top few chunks (a chunk missing from a list gets nothing from it)."""
    score: dict[int, float] = {}
    for r in rankings:
        for pos, cid in enumerate(r, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + pos)
    return sorted(score, key=lambda c: (-score[c], c))


def answer_recall(chunks: list[Chunk], ids: list[int], gold: list[str]) -> float:
    """Share of the gold phrases found in the text of the retrieved chunks."""
    text = normalize(" ".join(chunks[i].text for i in ids))
    return sum(normalize(g) in text for g in gold) / len(gold)


# --------------------------------------------------------------------------- (b) multi-hop

def make_station_corpus(n_lines: int = 6, per_line: int = 3, seed: int = 0):
    """A line document ('The X line serves A, B and C.') and one document per station that does NOT name its line,
    so the facts about a line's stations can only be reached through the line document. Returns (chunks, questions)."""
    rng = np.random.default_rng(seed)
    lines = ["Harbour", "Orchard", "Summit", "Lagoon", "Granite", "Meadow", "Cedar", "Falcon"][:n_lines]
    stations = ["Dockside", "Marlow", "Quay Street", "Applegate", "Fenwick", "Pearbrook", "Highcrest", "Ridgeway",
                "Cloudpass", "Saltmarsh", "Tidewater", "Reedmere", "Stonebridge", "Quarry Lane", "Ironhill",
                "Birchfield", "Elmshaw", "Larkspur", "Thornley", "Windhover", "Ashgrove", "Brackenfold",
                "Copperfield", "Dunmore"][:n_lines * per_line]
    chunks, questions = [], []
    for li, line in enumerate(lines):
        mine = stations[li * per_line:(li + 1) * per_line]
        listed = ", ".join(mine[:-1]) + " and " + mine[-1]
        chunks.append(Chunk(f"line{li}", f"line{li}", f"{line} line", f"The {line} line serves {listed}."))
        numbers = []
        for s in mine:
            n = int(rng.integers(40, 400))
            numbers.append(str(n))
            chunks.append(Chunk(f"st{len(chunks)}", f"st{len(chunks)}", s, f"{s} station has {n} parking spaces and {int(rng.integers(5, 60))} bike racks."))
        questions.append({"q": f"How many parking spaces do the stations on the {line} line have?", "line": line, "gold": [f"{n} parking spaces" for n in numbers]})
    order = rng.permutation(len(chunks))               # shuffle so position carries no information
    return [chunks[i] for i in order], questions


def extract_entities(chunk_text: str) -> list[str]:
    """Stand-in for 'list the station names in this text': the names after the word 'serves'."""
    m = re.search(r"serves (.+)\.", chunk_text)
    return re.split(r",\s*|\s+and\s+", m.group(1)) if m else []


def multi_hop_retrieve(index: BM25, chunks: list[Chunk], question: str, attribute: str = "parking spaces") -> tuple[list[int], int]:
    """Hop 1: retrieve the line document. Hop 2: one query per station it lists. Returns (chunk ids, retrieval calls)."""
    first = index.rank(question)[0]
    ids, calls = [first], 1
    for name in extract_entities(chunks[first].text):
        ids.append(index.rank(f"{name} station {attribute}")[0])
        calls += 1
    return ids, calls


# --------------------------------------------------------------------------- (c) routing

HR_DOCS = [
    ("vacation", "Employees accrue 1.5 vacation days per month. Unused vacation days carry over until 31 March of the next year."),
    ("sick", "Sick leave needs a doctor's note after 3 consecutive days. Tell your manager on the first morning of absence."),
    ("expenses", "Submit an expense claim form within 30 days of the purchase. Claims above 500 euros need director approval."),
    ("parental", "Parental leave is 16 weeks at full salary. Submit the leave request form at least 8 weeks before the due date."),
    ("remote", "Remote work is allowed for up to 3 days per week with manager approval. Send the request form each quarter."),
    ("review", "Performance reviews happen every June and December. Your manager shares the written review within 10 days."),
    ("payroll", "Salaries are paid on the 25th of each month. Payslips are published in the portal 3 days earlier."),
    ("training", "Each employee has a training budget of 1,200 euros per year. Submit the course request form for approval."),
    ("onboarding", "New hires receive a laptop on the first day. Your buddy will answer questions during the first 30 days."),
    ("notice", "The notice period is 2 months after the probation period. Resignations must be sent in writing to the HR team."),
    ("equipment", "Employees order equipment through IT. Shipping of a company laptop takes 5 days and the return form must be sent back within 14 days of leaving."),
    ("travel", "Business travel is booked through the travel desk. A travel claim form for a cancelled trip must be submitted within 10 days."),
]
ORDER_DOCS = [
    ("status", "Track the status of your order in your account. A confirmed order moves to packed within 1 business day."),
    ("shipping", "Standard shipping takes 3 to 5 business days. Express shipping arrives within 2 days and costs 9 euros."),
    ("returns", "You can return an item within 30 days of delivery. Print the return label from your account and send the parcel back."),
    ("refunds", "Refunds are issued to the original payment method within 5 days after we receive the returned parcel."),
    ("damaged", "If an item arrives damaged, send a photo within 7 days. We will ship a replacement at no cost."),
    ("cancel", "You can cancel an order before it is packed. After that, use the returns request form once it is delivered."),
    ("address", "You can change the delivery address up to 12 hours after placing the order. Use the form in your account."),
    ("giftcards", "Gift cards are valid for 3 years and cannot be returned for cash. They are delivered by email within 1 day."),
    ("international", "International shipping takes 7 to 14 days. Customs fees are paid by the recipient on delivery."),
    ("tracking", "A tracking number is emailed once the parcel leaves our warehouse. It can take 24 hours to show activity."),
    ("supplier", "Supplier invoices for bulk orders follow the expense claim form and must be submitted within 15 days of delivery."),
    ("holiday", "During the holiday season, orders placed on vacation days are packed on the next business day and the manager of the warehouse approves express shipping."),
    ("staff", "Staff orders placed by employees get a discount of 10 percent; the leave request form for pickup is available at the front desk."),
]
ROUTE_QUESTIONS = [
    ("How many vacation days do I earn each month?", "hr", "1.5 vacation days"),
    ("When do unused vacation days expire?", "hr", "31 March"),
    ("Do I need a doctor's note for two days off sick?", "hr", "3 consecutive days"),
    ("Who must I tell when I am sick?", "hr", "manager"),
    ("What is the limit for expense claims without approval?", "hr", "500 euros"),
    ("How soon after buying must I submit an expense claim?", "hr", "30 days"),
    ("How long is parental leave?", "hr", "16 weeks"),
    ("How early must the parental leave request form be sent?", "hr", "8 weeks"),
    ("How many days a week can I work remotely?", "hr", "3 days per week"),
    ("How often do I send the remote work request form?", "hr", "each quarter"),
    ("When are performance reviews held?", "hr", "June and December"),
    ("What day is salary paid?", "hr", "25th"),
    ("How much is the yearly training budget?", "hr", "1,200 euros"),
    ("What do new hires get on the first day?", "hr", "laptop"),
    ("How long is the notice period?", "hr", "2 months"),
    ("How do I track the status of my order?", "orders", "in your account"),
    ("How long does standard shipping take?", "orders", "3 to 5 business days"),
    ("How much does express shipping cost?", "orders", "9 euros"),
    ("How many days do I have to return an item?", "orders", "30 days of delivery"),
    ("Where do I get the return label?", "orders", "from your account"),
    ("How fast are refunds issued?", "orders", "within 5 days"),
    ("What if my item arrives damaged?", "orders", "photo within 7 days"),
    ("Can I cancel an order after it is packed?", "orders", "returns request form"),
    ("How long can I change the delivery address?", "orders", "12 hours"),
    ("How long are gift cards valid?", "orders", "3 years"),
    ("How long does international shipping take?", "orders", "7 to 14 days"),
    ("Who pays customs fees?", "orders", "recipient"),
    ("When do I get a tracking number?", "orders", "once the parcel leaves"),
    # contested: the other corpus has a document that shares the question's key words
    ("How many days do I have to submit the expense claim form?", "hr", "30 days"),
    ("What is the deadline to submit the travel claim form?", "hr", "10 days"),
    ("How many days does shipping of a company laptop take?", "hr", "5 days"),
    ("When must the return form for equipment be sent back?", "hr", "14 days"),
    ("How many days after delivery must supplier invoices be submitted?", "orders", "15 days"),
    ("Can I use the leave request form to pick up a staff order?", "orders", "front desk"),
    ("Does the manager approve express shipping at holiday time?", "orders", "warehouse"),
    ("How much is the staff discount?", "orders", "10 percent"),
]


def route_chunks() -> tuple[list[Chunk], list[str]]:
    """All documents of both corpora as chunks, and the corpus name ('hr' or 'orders') of each."""
    chunks, corpus = [], []
    for name, docs in (("hr", HR_DOCS), ("orders", ORDER_DOCS)):
        for key, text in docs:
            chunks.append(Chunk(f"{name}/{key}", name, key, text))
            corpus.append(name)
    return chunks, corpus


class KeywordRouter:
    """Send a question to the corpus whose documents share more of its (idf-weighted) words.
    Built from the corpora's own text: no labelled questions needed."""

    def __init__(self, chunks: list[Chunk], corpus: list[str]):
        from advanced_rag import terms
        self.terms = terms
        self.names = sorted(set(corpus))
        df: dict[str, dict[str, int]] = {n: {} for n in self.names}
        for c, n in zip(chunks, corpus):
            for t in set(terms(c.text)):
                df[n][t] = df[n].get(t, 0) + 1
        self.weight = {n: {t: d / (sum(1 for x in corpus if x == n)) for t, d in df[n].items()} for n in self.names}

    def scores(self, question: str) -> dict[str, float]:
        qt = set(self.terms(question))
        return {n: sum(self.weight[n].get(t, 0.0) * (1.0 - sum(self.weight[m].get(t, 0.0) for m in self.names if m != n)
                                                       / max(1, len(self.names) - 1)) for t in qt) for n in self.names}

    def route(self, question: str) -> str:
        s = self.scores(question)
        return max(self.names, key=lambda n: (s[n], n))
