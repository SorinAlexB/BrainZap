"""Information extraction and knowledge graphs from scratch: a synthetic world with a knowledge base and
text about it, pattern-based and supervised relation extraction, distant supervision and its label noise,
entity linking with alias priors and context, a triple store with pattern queries and rule inference, and
TransE knowledge-graph embeddings evaluated by filtered link prediction. Chapter 10.18."""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn

RELATIONS = ["born_in", "works_for", "headquartered_in", "located_in", "founded"]
SYLL = ["ka", "lo", "mi", "ren", "sa", "tor", "vel", "dan", "bri", "zo", "nu", "pe", "ga", "lin", "ro", "the"]


def _name(rng, parts=2):
    return "".join(rng.choice(SYLL) for _ in range(parts))


def make_world(n_people: int = 300, n_companies: int = 40, n_cities: int = 30, n_countries: int = 8, seed: int = 0,
               local_jobs: float = 0.8):
    """Entities with types and a knowledge base of (head, relation, tail) triples. Some companies share a
    short alias (e.g. two different 'X' firms, one a bank and one a robotics maker), which entity linking must
    resolve from context. With probability local_jobs a person works for a company headquartered in their
    birth city."""
    rng = random.Random(seed)
    used = set()

    def fresh(parts):
        for _ in range(10000):
            n = _name(rng, parts)
            if n not in used:
                used.add(n)
                return n
        raise ValueError("ran out of unique names; use more syllables")
    countries = [fresh(3) for _ in range(n_countries)]
    cities = [fresh(2) for _ in range(n_cities)]
    sectors = ["bank", "robotics", "airline", "pharma"]
    companies, aliases = [], defaultdict(list)
    for i in range(n_companies):
        short = fresh(2) if i % 4 else (companies[-1]["alias"] if companies else fresh(2))
        sector = sectors[i % 4]
        cid = f"{short}_{sector}"
        companies.append({"id": cid, "alias": short, "sector": sector})
        aliases[short].append(cid)
    people = [f"{fresh(3)}_{fresh(3)}" for _ in range(n_people)]
    types = {**{c: "COUNTRY" for c in countries}, **{c: "CITY" for c in cities},
             **{c["id"]: "ORG" for c in companies}, **{p: "PER" for p in people}}
    kb = set()
    for c in cities:
        kb.add((c, "located_in", rng.choice(countries)))
    for c in companies:
        kb.add((c["id"], "headquartered_in", rng.choice(cities)))
    hq = {h: t for h, r, t in kb if r == "headquartered_in"}
    by_city = defaultdict(list)
    for c, city in hq.items():
        by_city[city].append(c)
    for p in people:
        home = rng.choice(cities)
        kb.add((p, "born_in", home))
        local = by_city.get(home)
        # most people work for a company in their home city: this regularity is what link prediction can learn
        job = rng.choice(local) if local and rng.random() < local_jobs else rng.choice(companies)["id"]
        kb.add((p, "works_for", job))
    for c in companies:
        founder = rng.choice(people)
        kb.add((founder, "founded", c["id"]))
    return {"countries": countries, "cities": cities, "companies": companies, "people": people,
            "types": types, "kb": kb, "aliases": dict(aliases)}


def surface(world, e: str) -> str:
    """How an entity is written in text: people as 'first last', companies by their (possibly shared)
    alias."""
    if world["types"][e] == "PER":
        return e.replace("_", " ")
    if world["types"][e] == "ORG":
        return e.split("_")[0]
    return e


TEMPLATES = {
    "born_in": ["{h} was born in {t} .", "{h} , a native of {t} , studied law .", "born in {t} , {h} moved abroad young ."],
    "works_for": ["{h} works for {t} .", "{h} is an engineer at {t} .", "{t} hired {h} last year ."],
    "headquartered_in": ["{h} is based in {t} .", "{h} has its head office in {t} .", "in {t} , {h} runs its headquarters ."],
    "located_in": ["{h} is a city in {t} .", "{h} lies in the north of {t} .", "{t} 's second city is {h} ."],
    "founded": ["{h} founded {t} .", "{t} was started by {h} .", "{h} is the founder of {t} ."],
    None: ["{h} was never born in {t} , despite the rumours .", "{h} never worked for {t} .", "{h} visited {t} last week .", "{h} criticised {t} in an interview .", "{h} and {t} were mentioned in the report .",
           "{h} flew to {t} for a conference ."],
}
# Phrasings that only appear in held-out text, to test whether an extractor generalises beyond its training templates.
UNSEEN = {"born_in": "{h} grew up in {t} , where she was born .", "works_for": "{h} joined {t} as a manager .",
          "headquartered_in": "{h} keeps its main office in {t} .", "located_in": "{h} is a port town in {t} .",
          "founded": "{h} set up {t} in a garage ."}
SECTOR_WORDS = {"bank": ["loans", "deposits", "interest rates"], "robotics": ["robots", "sensors", "automation"],
                "airline": ["flights", "pilots", "routes"], "pharma": ["drugs", "trials", "vaccines"]}


def make_sentences(world, n: int, seed: int = 0, none_share: float = 0.3, unseen_share: float = 0.0):
    """Sentences, each mentioning a head and a tail entity, with the gold relation (None if the sentence
    does not express one). With unseen_share > 0, that share of relation sentences use phrasings from UNSEEN.
    Relation sentences express a KB triple. 'None' sentences pair entities at random,
    and sometimes pair entities that do have a KB relation, which is what makes distant supervision noisy.
    Company mentions sometimes come with a sector cue ('the bank X', 'X , known for its robots ,')."""
    rng = random.Random(seed)
    kb = sorted(world["kb"])
    kb_by_types = defaultdict(list)
    for h, r, t in kb:
        kb_by_types[(world["types"][h], world["types"][t])].append((h, r, t))
    entities = sorted(world["types"])
    out = []
    for _ in range(n):
        if rng.random() < none_share:
            pair_kind = rng.choice(list(kb_by_types))
            if rng.random() < 0.4:            # entities that are related in the KB, in a sentence that does not say so
                h, _, t = rng.choice(kb_by_types[pair_kind])
            else:
                h = rng.choice([e for e in entities if world["types"][e] == pair_kind[0]])
                t = rng.choice([e for e in entities if world["types"][e] == pair_kind[1]])
            rel, tmpl, novel = None, rng.choice(TEMPLATES[None]), False
        else:
            h, rel, t = rng.choice(kb)
            novel = rng.random() < unseen_share
            tmpl = UNSEEN[rel] if novel else rng.choice(TEMPLATES[rel])
        hs, ts = surface(world, h), surface(world, t)
        text = tmpl.format(h=hs, t=ts)
        for e, s in ((h, hs), (t, ts)):
            if world["types"][e] == "ORG" and rng.random() < 0.5:
                sector = e.split("_")[1]
                cue = rng.choice(SECTOR_WORDS[sector])
                text = text.replace(s, f"{s} ( known for {cue} )", 1)
        out.append({"text": text, "head": h, "tail": t, "head_text": hs, "tail_text": ts, "relation": rel, "unseen": novel})
    return out


# ---------------------------------------------------------------- relation extraction
PATTERNS = {"born_in": ["was born in"], "works_for": ["works for"], "headquartered_in": ["is based in"],
            "located_in": ["is a city in"], "founded": ["founded"]}


def pattern_extract(s) -> str | None:
    """Hand-written patterns: the relation whose phrase appears between head and tail."""
    text = s["text"]
    i, j = text.find(s["head_text"]), text.find(s["tail_text"])
    if i < 0 or j < 0 or j < i:
        return None
    between = text[i + len(s["head_text"]):j]
    for rel, pats in PATTERNS.items():
        if any(p in between for p in pats):
            return rel
    return None


def re_features(world, s) -> dict:
    """Words between the two mentions, their order, the entity types, and the words just outside."""
    words = s["text"].split()
    text = s["text"]
    hi, ti = text.find(s["head_text"]), text.find(s["tail_text"])
    first, second = (s["head_text"], s["tail_text"]) if hi <= ti else (s["tail_text"], s["head_text"])
    a = text.find(first) + len(first)
    b = text.find(second, a)
    between = text[a:b].split()
    f = {f"types={world['types'][s['head']]}>{world['types'][s['tail']]}": 1, f"head_first={hi <= ti}": 1,
         f"n_between={min(len(between), 6)}": 1}
    for w in between:
        f["btw=" + w] = 1
    for x, y in zip(between, between[1:]):
        f[f"btw2={x}_{y}"] = 1
    before = text[:text.find(first)].split()[-2:]
    for w in before:
        f["before=" + w] = 1
    return f


class RelationClassifier:
    def fit(self, world, sents, labels=None, C: float = 1.0):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        y = [str(s["relation"]) for s in sents] if labels is None else [str(l) for l in labels]
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=3000).fit(self.vec.fit_transform([re_features(world, s) for s in sents]), y)
        self.world = world
        return self

    def predict(self, sents):
        p = self.clf.predict(self.vec.transform([re_features(self.world, s) for s in sents]))
        return [None if x == "None" else x for x in p]


def prf(pred, gold, ignore=None) -> tuple[float, float, float]:
    """Micro precision, recall and F1 over relation labels, treating `ignore` (no relation) as negative."""
    tp = sum(p == g and p != ignore for p, g in zip(pred, gold))
    npred = sum(p != ignore for p in pred)
    ngold = sum(g != ignore for g in gold)
    prec, rec = tp / max(npred, 1), tp / max(ngold, 1)
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def distant_labels(world, sents):
    """Distant supervision (Mintz et al.): label a sentence with relation r if (head, r, tail) is in the KB,
    whatever the sentence actually says."""
    lookup = {(h, t): r for h, r, t in world["kb"]}
    return [lookup.get((s["head"], s["tail"])) for s in sents]


# ---------------------------------------------------------------- entity linking
def link_prior(world, mention: str, counts: Counter) -> str:
    """The candidate entity most often meant by this alias in training data (the 'popularity prior')."""
    cands = world["aliases"].get(mention, [])
    return max(cands, key=lambda c: (counts[c], c)) if cands else None


def link_context(world, mention: str, text: str, counts: Counter, sector_words=SECTOR_WORDS) -> str:
    """Prior plus context: prefer a candidate whose sector words appear in the sentence; fall back to the
    prior."""
    cands = world["aliases"].get(mention, [])
    if not cands:
        return None
    scored = [(sum(w in text for w in sector_words[c.split("_")[1]]), counts[c], c) for c in cands]
    return max(scored)[2]


# ---------------------------------------------------------------- triple store
class TripleStore:
    """A set of (subject, predicate, object) triples with indexes, and conjunctive pattern queries where
    strings starting with '?' are variables (the core of SPARQL's basic graph patterns)."""

    def __init__(self, triples=()):
        self.triples = set()
        self.by_p = defaultdict(set)
        for t in triples:
            self.add(t)

    def add(self, t):
        if t not in self.triples:
            self.triples.add(t)
            self.by_p[t[1]].add(t)

    def match(self, pattern, binding):
        s, p, o = (binding.get(x, x) if isinstance(x, str) and x.startswith("?") else x for x in pattern)
        pool = self.by_p[p] if not p.startswith("?") else self.triples
        for t in pool:
            new = dict(binding)
            ok = True
            for var, val in zip((s, p, o), t):
                if var.startswith("?"):
                    if new.get(var, val) != val:
                        ok = False
                        break
                    new[var] = val
                elif var != val:
                    ok = False
                    break
            if ok:
                yield new

    def query(self, patterns):
        results = [{}]
        for pat in patterns:
            results = [b2 for b in results for b2 in self.match(pat, b)]
        return results

    def infer(self, rules, max_rounds: int = 5) -> int:
        """Forward chaining: a rule is (body patterns, head pattern); add head triples for every match until
        nothing new is derived. Returns the number of new triples."""
        added = 0
        for _ in range(max_rounds):
            new = []
            for body, head in rules:
                for b in self.query(body):
                    t = tuple(b.get(x, x) for x in head)
                    if t not in self.triples:
                        new.append(t)
            if not new:
                break
            for t in new:
                self.add(t)
            added += len(set(new))
        return added


# ---------------------------------------------------------------- TransE
class TransE(nn.Module):
    """Bordes et al. 2013: entities and relations are vectors and a true triple has h + r close to t.
    Score = -||h + r - t||."""

    def __init__(self, n_ent: int, n_rel: int, dim: int = 32):
        super().__init__()
        self.E = nn.Embedding(n_ent, dim)
        self.R = nn.Embedding(n_rel, dim)
        nn.init.uniform_(self.E.weight, -6 / dim ** 0.5, 6 / dim ** 0.5)
        nn.init.uniform_(self.R.weight, -6 / dim ** 0.5, 6 / dim ** 0.5)

    def score(self, h, r, t):
        return -(self.E(h) + self.R(r) - self.E(t)).norm(dim=-1)


def train_transe(triples, n_ent, n_rel, dim: int = 32, epochs: int = 200, margin: float = 1.0, lr: float = 0.01,
                 seed: int = 0) -> TransE:
    """Margin ranking loss against corrupted triples (replace head or tail by a random entity), entity vectors
    renormalised to unit length each step."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    m = TransE(n_ent, n_rel, dim)
    opt = torch.optim.Adam(m.parameters(), lr)
    T = torch.tensor(triples)
    for _ in range(epochs):
        with torch.no_grad():
            m.E.weight.data = nn.functional.normalize(m.E.weight.data, dim=1)
        perm = torch.randperm(len(T), generator=g)
        for i in range(0, len(T), 256):
            b = T[perm[i:i + 256]]
            h, r, t = b[:, 0], b[:, 1], b[:, 2]
            corrupt = torch.randint(0, n_ent, (len(b),), generator=g)
            head_side = torch.rand(len(b), generator=g) < 0.5
            h2 = torch.where(head_side, corrupt, h)
            t2 = torch.where(head_side, t, corrupt)
            loss = torch.relu(margin - m.score(h, r, t) + m.score(h2, r, t2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def link_prediction(model, test, all_true, n_ent, filtered: bool = True):
    """Rank the true tail among all entities for (h, r, ?). Filtered: other known true tails are removed
    from the ranking. Returns mean reciprocal rank and Hits@1 and Hits@10."""
    true_tails = defaultdict(set)
    for h, r, t in all_true:
        true_tails[(h, r)].add(t)
    ranks = []
    ents = torch.arange(n_ent)
    for h, r, t in test:
        s = model.score(torch.full((n_ent,), h), torch.full((n_ent,), r), ents)
        if filtered:
            for o in true_tails[(h, r)]:
                if o != t:
                    s[o] = -np.inf
        ranks.append(int((s > s[t]).sum()) + 1)
    ranks = np.array(ranks)
    return float(np.mean(1 / ranks)), float(np.mean(ranks <= 1)), float(np.mean(ranks <= 10))


def popularity_baseline(train, test, all_true, n_ent):
    """Rank tails by how often they appear as the tail of this relation in training (filtered), the
    baseline any KG embedding must beat."""
    freq = defaultdict(Counter)
    for h, r, t in train:
        freq[r][t] += 1
    true_tails = defaultdict(set)
    for h, r, t in all_true:
        true_tails[(h, r)].add(t)
    ranks = []
    for h, r, t in test:
        s = np.array([freq[r][e] for e in range(n_ent)], dtype=float) + np.random.default_rng(0).random(n_ent) * 1e-3
        for o in true_tails[(h, r)]:
            if o != t:
                s[o] = -np.inf
        ranks.append(int((s > s[t]).sum()) + 1)
    ranks = np.array(ranks)
    return float(np.mean(1 / ranks)), float(np.mean(ranks <= 1)), float(np.mean(ranks <= 10))
