"""Part-of-speech tagging and dependency parsing from scratch: a generated treebank with real ambiguity,
a most-frequent-tag baseline, an HMM tagger with Viterbi, an averaged perceptron tagger, dependency trees
and projectivity, the arc-standard transition system with its static oracle, a greedy transition parser,
and a graph-based parser decoded with the Chu-Liu-Edmonds algorithm. Chapter 10.14."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

import numpy as np

# ---------------------------------------------------------------- a small treebank
# Universal POS tags: DET, ADJ, NOUN, PROPN, PRON, VERB, AUX, ADP, PUNCT.
LEX = {
    "DET": ["the", "a", "every", "this"],
    "ADJ": ["old", "red", "small", "happy", "light", "quiet", "young"],
    "NOUN": ["man", "dog", "duck", "saw", "telescope", "park", "book", "fish", "watch", "knife", "cake",
             "girl", "garden", "light", "can", "river", "table", "friend", "picture", "fork"],
    "PROPN": ["anna", "bob", "paris", "maria"],
    "PRON": ["she", "he", "they", "it"],
    "VERB": ["saw", "ate", "watched", "found", "book", "fish", "watch", "duck", "liked", "cut", "light",
             "painted", "took", "can"],
    "AUX": ["can", "will", "must"],
    "ADP": ["with", "in", "near", "of", "on"],
}
INSTRUMENTS = {"telescope", "knife", "fork"}
SUFFIXES = {"NOUN": ["tion", "ness", "er", "ment", "ity"], "VERB": ["ed", "ized", "ated"],
            "ADJ": ["ous", "ful", "ive", "al"], "PROPN": ["ville", "son", "ia"]}


def open_class_pools(size: int = 400, seed: int = 123) -> dict[str, list[str]]:
    """For each open class, the hand-written words followed by `size` invented words with typical
    suffixes (gravitation, blorked, zenful, ...). Words are later drawn with Zipfian frequencies, so many
    invented words are rare and unseen in training, as in real text."""
    rng = random.Random(seed)
    cons, vows = "bcdfghjklmnprstvz", "aeiou"
    pools = {}
    for tag, sufs in SUFFIXES.items():
        made = set()
        while len(made) < size:
            stem = "".join(rng.choice(cons) + rng.choice(vows) for _ in range(rng.choice([1, 2])))
            made.add(stem + rng.choice(sufs))
        pools[tag] = LEX[tag] + sorted(made)
    return pools


POOLS = open_class_pools()
LABELS = ["root", "nsubj", "obj", "det", "amod", "case", "nmod", "obl", "aux", "punct"]


class Gen:
    """A tiny probabilistic grammar that emits (words, tags, heads, labels). Heads are 1-based; 0 is ROOT.
    Prepositional phrases attach to the verb (obl) when the preposition is 'with' and its noun is an
    instrument, and to the noun (nmod) otherwise: a lexical rule a good parser must learn."""

    def __init__(self, rng: random.Random, noise: float = 0.05):
        self.r = rng
        self.noise = noise
        self.w, self.t, self.h, self.l = [], [], [], []

    def pick(self, tag):
        """Closed classes uniformly; open classes with Zipfian weights 1 / rank, hand-written words first."""
        if tag not in POOLS:
            return self.r.choice(LEX[tag])
        pool = POOLS[tag]
        if self.r.random() < 0.6:
            return self.r.choice(LEX[tag])
        return self.r.choices(pool, weights=[1 / (k + 1) for k in range(len(pool))])[0]

    def add(self, word, tag, head=None, label=None):
        self.w.append(word)
        self.t.append(tag)
        self.h.append(head)
        self.l.append(label)
        return len(self.w)          # 1-based index

    def noun_phrase(self, allow_pp=True):
        r = self.r
        kind = r.random()
        if kind < 0.15:
            return self.add(self.pick("PRON"), "PRON"), []
        if kind < 0.27:
            return self.add(self.pick("PROPN"), "PROPN"), []
        deps = [self.add(self.pick("DET"), "DET", None, "det")]
        for _ in range(r.choice([0, 0, 1, 1, 2])):
            deps.append(self.add(self.pick("ADJ"), "ADJ", None, "amod"))
        head = self.add(self.pick("NOUN"), "NOUN")
        for d in deps:
            self.h[d - 1] = head
        pps = []
        if allow_pp and r.random() < 0.35:
            pps.append(self.prep_phrase())
        return head, pps

    def prep_phrase(self):
        r = self.r
        p = self.add(self.pick("ADP"), "ADP", None, "case")
        n, inner = self.noun_phrase(allow_pp=False)
        self.h[p - 1] = n
        return n

    def sentence(self):
        r = self.r
        subj, subj_pps = self.noun_phrase()
        aux = self.add(self.pick("AUX"), "AUX", None, "aux") if r.random() < 0.25 else None
        verb = self.add(self.pick("VERB"), "VERB", 0, "root")
        self.h[subj - 1], self.l[subj - 1] = verb, "nsubj"
        for n in subj_pps:
            self.h[n - 1], self.l[n - 1] = subj, "nmod"
        if aux:
            self.h[aux - 1] = verb
        obj = None
        if r.random() < 0.85:
            obj, obj_pps = self.noun_phrase(allow_pp=False)
            self.h[obj - 1], self.l[obj - 1] = verb, "obj"
        last_noun = obj
        for _ in range(r.choice([0, 1, 1, 2])):
            p_index = len(self.w)
            n = self.prep_phrase()
            prep = self.w[p_index]
            if prep == "with" and self.w[n - 1] in INSTRUMENTS:
                head = verb                                      # ate the cake with a fork
            elif prep == "of" and last_noun is not None:
                head = last_noun                                 # the picture of a river
            elif prep in ("in", "near", "on") and self.w[n - 1] in ("park", "garden", "river", "table", "paris"):
                head = verb if r.random() < 0.7 else (last_noun or verb)   # a place: usually where it happened
            else:
                head = last_noun if last_noun is not None else verb
            if r.random() < self.noise:                         # genuinely ambiguous or noisy annotation
                head = verb if head != verb else (last_noun or verb)
            self.h[n - 1], self.l[n - 1] = head, "obl" if head == verb else "nmod"
            last_noun = n
        self.add(".", "PUNCT", verb, "punct")
        return self.w, self.t, self.h, self.l


def make_treebank(n: int, seed: int = 0) -> list[tuple[list, list, list, list]]:
    """n sentences as (words, tags, heads, labels)."""
    rng = random.Random(seed)
    return [Gen(rng).sentence() for _ in range(n)]


# ---------------------------------------------------------------- tagging
def tag_accuracy(pred: list[list[str]], gold: list[list[str]], mask=None) -> float:
    """Token accuracy, optionally only where mask (a parallel list of booleans) is True."""
    ok = tot = 0
    for i, (p, g) in enumerate(zip(pred, gold)):
        for j, (a, b) in enumerate(zip(p, g)):
            if mask is None or mask[i][j]:
                ok += a == b
                tot += 1
    return ok / max(tot, 1)


class MostFrequentTagger:
    """Each word gets its most frequent training tag; unknown words get the most frequent tag overall."""

    def fit(self, sents):
        c = defaultdict(Counter)
        allc = Counter()
        for w, t, *_ in sents:
            for a, b in zip(w, t):
                c[a][b] += 1
                allc[b] += 1
        self.best = {a: cc.most_common(1)[0][0] for a, cc in c.items()}
        self.default = allc.most_common(1)[0][0]
        return self

    def tag(self, words):
        return [self.best.get(w, self.default) for w in words]


class HMMTagger:
    """A bigram HMM: P(tags, words) = prod P(t_i | t_{i-1}) P(w_i | t_i), with add-k smoothing and an
    unknown-word model that uses the word's suffix class. Decoded with Viterbi in log space."""

    def __init__(self, k: float = 0.1):
        self.k = k

    def fit(self, sents):
        self.tags = sorted({t for _, ts, *_ in sents for t in ts})
        self.ti = {t: i for i, t in enumerate(self.tags)}
        T = len(self.tags)
        trans = np.full((T + 1, T), self.k)        # row T is the start state
        emit = defaultdict(lambda: np.zeros(T))
        for w, ts, *_ in sents:
            prev = T
            for a, b in zip(w, ts):
                trans[prev, self.ti[b]] += 1
                emit[a][self.ti[b]] += 1
                prev = self.ti[b]
        self.logA = np.log(trans / trans.sum(1, keepdims=True))
        counts = np.array(list(emit.values()))
        tag_tot = counts.sum(0)
        self.vocab = {w: i for i, w in enumerate(emit)}
        self.logB = np.log((counts + self.k) / (tag_tot + self.k * (len(emit) + 1)))
        # unknown words: the tag distribution of words seen once (hapax legomena)
        hapax = counts[counts.sum(1) == 1].sum(0) + 1
        self.log_unk = np.log(hapax / hapax.sum()) + np.log(self.k / (tag_tot + self.k * (len(emit) + 1)))
        return self

    def emissions(self, words):
        return np.array([self.logB[self.vocab[w]] if w in self.vocab else self.log_unk for w in words])

    def tag(self, words):
        E = self.emissions(words)
        n, T = E.shape
        V = self.logA[T] + E[0]
        back = np.zeros((n, T), dtype=int)
        for i in range(1, n):
            scores = V[:, None] + self.logA[:T]
            back[i] = scores.argmax(0)
            V = scores.max(0) + E[i]
        best = [int(V.argmax())]
        for i in range(n - 1, 0, -1):
            best.append(back[i, best[-1]])
        return [self.tags[j] for j in best[::-1]]


def tagger_features(words, i, prev_tag, prev2_tag):
    w = words[i]
    f = [f"w={w}", f"suf3={w[-3:]}", f"suf2={w[-2:]}", f"pre1={w[0]}", f"t-1={prev_tag}",
         f"t-2,t-1={prev2_tag},{prev_tag}", f"w-1={words[i - 1] if i else '<s>'}",
         f"w+1={words[i + 1] if i + 1 < len(words) else '</s>'}", "bias"]
    f.append(f"t-1,w={prev_tag},{w}")
    return f


class PerceptronTagger:
    """Greedy left-to-right tagger with an averaged perceptron over sparse features (word, suffixes,
    neighbouring words, previous tags). Averaging the weights over all updates reduces overfitting."""

    def fit(self, sents, epochs: int = 5, seed: int = 0):
        self.tags = sorted({t for _, ts, *_ in sents for t in ts})
        self.w = defaultdict(float)
        self.totals = defaultdict(float)
        self.stamps = defaultdict(int)
        self.c = 0
        data = list(sents)
        rng = random.Random(seed)
        for _ in range(epochs):
            rng.shuffle(data)
            for words, gold, *_ in data:
                p1, p2 = "<s>", "<s>"
                for i in range(len(words)):
                    feats = tagger_features(words, i, p1, p2)
                    guess = self._predict(feats)
                    self.c += 1
                    if guess != gold[i]:
                        for f in feats:
                            self._upd(f, gold[i], 1.0)
                            self._upd(f, guess, -1.0)
                    p2, p1 = p1, gold[i]
        for k in self.w:
            self.totals[k] += (self.c - self.stamps[k]) * self.w[k]
            self.w[k] = self.totals[k] / self.c
        return self

    def _upd(self, f, t, v):
        k = (f, t)
        self.totals[k] += (self.c - self.stamps[k]) * self.w[k]
        self.stamps[k] = self.c
        self.w[k] += v

    def _predict(self, feats):
        return max(self.tags, key=lambda t: sum(self.w.get((f, t), 0.0) for f in feats))

    def tag(self, words):
        out, p1, p2 = [], "<s>", "<s>"
        for i in range(len(words)):
            t = self._predict(tagger_features(words, i, p1, p2))
            out.append(t)
            p2, p1 = p1, t
        return out


# ---------------------------------------------------------------- dependency trees
def is_projective(heads: list[int]) -> bool:
    """No two arcs cross when drawn above the sentence (heads 1-based, 0 = ROOT)."""
    arcs = [(min(h, d), max(h, d)) for d, h in enumerate(heads, start=1)]
    for a, b in arcs:
        for c, d in arcs:
            if a < c < b < d:
                return False
    return True


def is_tree(heads: list[int], single_root: bool = True) -> bool:
    """Following heads from any word reaches ROOT without a cycle, and (if single_root) exactly one word
    attaches to ROOT, as Universal Dependencies requires."""
    if single_root and sum(h == 0 for h in heads) != 1:
        return False
    for d in range(1, len(heads) + 1):
        seen, x = set(), d
        while x != 0:
            if x in seen:
                return False
            seen.add(x)
            x = heads[x - 1]
    return True


def attachment_scores(pred_heads, pred_labels, gold_heads, gold_labels, ignore_punct: bool = True,
                      tags=None):
    """Unlabelled and labelled attachment scores: the fraction of words with the right head (UAS) and the
    right head and label (LAS)."""
    u = l = n = 0
    for s in range(len(gold_heads)):
        for i in range(len(gold_heads[s])):
            if ignore_punct and tags is not None and tags[s][i] == "PUNCT":
                continue
            n += 1
            if pred_heads[s][i] == gold_heads[s][i]:
                u += 1
                l += pred_labels[s][i] == gold_labels[s][i]
    return u / n, l / n


# ---------------------------------------------------------------- arc-standard transitions
SHIFT, LEFT, RIGHT = "SHIFT", "LEFT", "RIGHT"


def apply(action: str, label, stack, buffer, heads, labels):
    """Arc-standard: SHIFT moves the next word onto the stack; LEFT makes the top the head of the second
    and pops the second; RIGHT makes the second the head of the top and pops the top."""
    if action == SHIFT:
        stack.append(buffer.pop(0))
    elif action == LEFT:
        dep = stack.pop(-2)
        heads[dep - 1], labels[dep - 1] = stack[-1], label
    else:
        dep = stack.pop()
        heads[dep - 1], labels[dep - 1] = stack[-1], label


def legal(stack, buffer) -> list[str]:
    acts = []
    if buffer:
        acts.append(SHIFT)
    if len(stack) >= 2 and stack[-2] != 0:
        acts.append(LEFT)
    if len(stack) >= 2 and (stack[-2] != 0 or not buffer):
        acts.append(RIGHT)
    return acts


def oracle(heads: list[int], labels: list[str]):
    """The static oracle for arc-standard: LEFT if the second is a dependent of the top; RIGHT if the top is
    a dependent of the second and all the top's own dependents are attached; otherwise SHIFT. Yields
    (stack, buffer, action, label) for every step. Works for projective trees only."""
    n = len(heads)
    stack, buffer = [0], list(range(1, n + 1))
    got = [None] * n
    gotl = [None] * n
    remaining = Counter(heads)
    while buffer or len(stack) > 1:
        s = list(stack), list(buffer)
        if len(stack) >= 2 and stack[-2] != 0 and heads[stack[-2] - 1] == stack[-1]:
            a, lab = LEFT, labels[stack[-2] - 1]
        elif len(stack) >= 2 and heads[stack[-1] - 1] == stack[-2] and remaining[stack[-1]] == 0:
            a, lab = RIGHT, labels[stack[-1] - 1]
        else:
            if not buffer:
                raise ValueError("tree is not projective")
            a, lab = SHIFT, None
        if a == LEFT:
            remaining[stack[-1]] -= 1
        elif a == RIGHT:
            remaining[stack[-2]] -= 1
        yield s[0], s[1], a, lab
        apply(a, lab, stack, buffer, got, gotl)


def parser_features(stack, buffer, words, tags, heads, labels):
    """Features of the top two stack items, the first two buffer items, and the leftmost and rightmost
    dependents found so far (the classic Chen and Manning templates, as sparse strings)."""
    def w(i):
        return "<root>" if i == 0 else words[i - 1]

    def t(i):
        return "<root>" if i == 0 else tags[i - 1]

    def kids(i):
        return [d for d in range(1, len(heads) + 1) if heads[d - 1] == i]

    f = {}
    s0 = stack[-1] if stack else None
    s1 = stack[-2] if len(stack) >= 2 else None
    b0 = buffer[0] if buffer else None
    b1 = buffer[1] if len(buffer) >= 2 else None
    for name, i in (("s0", s0), ("s1", s1), ("b0", b0), ("b1", b1)):
        f[f"{name}w={w(i) if i is not None else '-'}"] = 1
        f[f"{name}t={t(i) if i is not None else '-'}"] = 1
    f[f"s1t,s0t={t(s1) if s1 is not None else '-'},{t(s0) if s0 is not None else '-'}"] = 1
    f[f"s0t,b0t={t(s0) if s0 is not None else '-'},{t(b0) if b0 is not None else '-'}"] = 1
    f[f"s1w,s0t={w(s1) if s1 is not None else '-'},{t(s0) if s0 is not None else '-'}"] = 1
    f[f"s1t,s0w={t(s1) if s1 is not None else '-'},{w(s0) if s0 is not None else '-'}"] = 1
    for name, i in (("s0", s0), ("s1", s1)):
        if i is not None and i > 0:
            k = kids(i)
            if k:
                f[f"{name}lc_lab={labels[min(k) - 1]}"] = 1
                f[f"{name}rc_lab={labels[max(k) - 1]}"] = 1
                f[f"{name}rc_w={w(max(k))}"] = 1
    if s0 is not None and s1 is not None:
        f[f"dist={min(abs(s0 - s1), 5)}"] = 1
    # the prepositional object of a PP on top of the stack: which preposition introduced it
    if s0 is not None and s0 > 0:
        case = [d for d in range(1, len(heads) + 1) if heads[d - 1] == s0 and labels[d - 1] == "case"]
        if case:
            f[f"s0case={words[case[0] - 1]}"] = 1
            f[f"s0case,s0w={words[case[0] - 1]},{w(s0)}"] = 1
            f[f"s0case,s1t={words[case[0] - 1]},{t(s1) if s1 is not None else '-'}"] = 1
    return f


class TransitionParser:
    """Greedy arc-standard parser: a logistic regression predicts the next (action, label) from the
    configuration's features; illegal actions are masked."""

    def fit(self, sents, C: float = 1.0):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        X, y = [], []
        for words, tags, heads, labels in sents:
            got, gotl = [None] * len(words), [None] * len(words)
            for stack, buffer, a, lab in oracle(heads, labels):
                X.append(parser_features(stack, buffer, words, tags, got, gotl))
                y.append(a if a == SHIFT else f"{a}:{lab}")
                apply(a, lab, stack, buffer, got, gotl)
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=2000)
        self.clf.fit(self.vec.fit_transform(X), y)
        self.classes = list(self.clf.classes_)
        return self

    def parse(self, words, tags):
        n = len(words)
        stack, buffer = [0], list(range(1, n + 1))
        heads, labels = [None] * n, [None] * n
        while buffer or len(stack) > 1:
            ok = legal(stack, buffer)
            p = self.clf.predict_log_proba(self.vec.transform([parser_features(stack, buffer, words, tags, heads, labels)]))[0]
            order = np.argsort(-p)
            for j in order:
                c = self.classes[j]
                a, _, lab = c.partition(":")
                if a in ok:
                    apply(a, lab or None, stack, buffer, heads, labels)
                    break
        return [h if h is not None else 0 for h in heads], labels


# ---------------------------------------------------------------- graph-based parsing
def chu_liu_edmonds(scores: np.ndarray) -> list[int]:
    """Maximum spanning arborescence rooted at node 0. scores[h, d] is the score of arc h -> d (node 0 is
    ROOT). Returns heads for nodes 1..n. Several words may attach to ROOT; to force a single root, run it
    once per candidate root child with the other ROOT arcs removed and keep the best. Greedy best head per node; if that makes a cycle, contract the cycle
    into one node with adjusted scores, solve recursively, and expand."""
    n = scores.shape[0]
    S = scores.copy().astype(float)
    np.fill_diagonal(S, -np.inf)
    S[:, 0] = -np.inf
    heads = S.argmax(0)
    heads[0] = -1
    cycle = _find_cycle(heads)
    if cycle is None:
        return [int(h) for h in heads[1:]]
    cyc = set(cycle)
    rest = [i for i in range(n) if i not in cyc]
    m = len(rest)                      # the contracted node gets index m
    idx = {v: k for k, v in enumerate(rest)}
    cyc_score = sum(S[heads[v], v] for v in cycle)
    T = np.full((m + 1, m + 1), -np.inf)
    enter, leave = {}, {}
    for u in rest:
        for v in rest:
            if u != v:
                T[idx[u], idx[v]] = S[u, v]
        # arcs into the cycle: replace the cycle arc into v
        best, arg = -np.inf, None
        for v in cycle:
            val = S[u, v] - S[heads[v], v] + cyc_score
            if val > best:
                best, arg = val, v
        T[idx[u], m], enter[u] = best, arg
        # arcs out of the cycle
        best, arg = -np.inf, None
        for v in cycle:
            if S[v, u] > best:
                best, arg = S[v, u], v
        T[m, idx[u]], leave[u] = best, arg
    sub = chu_liu_edmonds(T)           # heads for contracted nodes 1..m
    sub_heads = [-1] + sub
    out = heads.copy()
    for k, u in enumerate(rest):
        if k == 0:
            continue
        h = sub_heads[k]
        out[u] = leave[u] if h == m else rest[h]
    h = sub_heads[m]
    u = rest[h]
    v = enter[u]
    for w in cycle:
        out[w] = heads[w]
    out[v] = u
    return [int(x) for x in out[1:]]


def _find_cycle(heads):
    n = len(heads)
    color = [0] * n
    for s in range(1, n):
        path, x = [], s
        while x != -1 and color[x] == 0:
            color[x] = 1
            path.append(x)
            x = heads[x]
        if x != -1 and color[x] == 1 and x in path:
            return path[path.index(x):]
        for p in path:
            color[p] = 2
    return None


def arc_features(words, tags, h, d):
    hw = "<root>" if h == 0 else words[h - 1]
    ht = "<root>" if h == 0 else tags[h - 1]
    dw, dt = words[d - 1], tags[d - 1]
    dist = min(abs(h - d), 6) * (1 if h < d else -1)
    between = sorted({tags[i - 1] for i in range(min(h, d) + 1, max(h, d))} & {"VERB", "ADP", "NOUN"})
    case = [words[i - 1] for i in range(max(1, d - 4), d) if tags[i - 1] == "ADP"]
    f = {f"ht={ht}": 1, f"dt={dt}": 1, f"ht,dt={ht},{dt}": 1, f"ht,dt,dist={ht},{dt},{dist}": 1,
         f"hw,dt={hw},{dt}": 1, f"ht,dw={ht},{dw}": 1, f"hw,dw={hw},{dw}": 1, f"dist={dist}": 1,
         f"between={'+'.join(between)},{ht},{dt}": 1}
    if case and dt in ("NOUN", "PROPN", "PRON"):
        f[f"case,dw,ht={case[-1]},{dw},{ht}"] = 1
        f[f"case,ht={case[-1]},{ht}"] = 1
    return f


class GraphParser:
    """Arc-factored parser: a logistic regression scores every possible arc (is h the head of d?), and the
    tree with the highest total log-probability is found with Chu-Liu-Edmonds."""

    def fit(self, sents, C: float = 1.0):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        X, y = [], []
        for words, tags, heads, _ in sents:
            n = len(words)
            for d in range(1, n + 1):
                for h in range(0, n + 1):
                    if h != d:
                        X.append(arc_features(words, tags, h, d))
                        y.append(int(heads[d - 1] == h))
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=2000)
        self.clf.fit(self.vec.fit_transform(X), y)
        return self

    def arc_scores(self, words, tags) -> np.ndarray:
        n = len(words)
        pairs = [(h, d) for d in range(1, n + 1) for h in range(0, n + 1) if h != d]
        p = self.clf.predict_log_proba(self.vec.transform([arc_features(words, tags, h, d) for h, d in pairs]))[:, 1]
        S = np.full((n + 1, n + 1), -np.inf)
        for (h, d), v in zip(pairs, p):
            S[h, d] = v
        return S

    def parse(self, words, tags, decode: str = "mst"):
        S = self.arc_scores(words, tags)
        if decode == "greedy":
            return [int(S[:, d].argmax()) for d in range(1, len(words) + 1)]
        return chu_liu_edmonds(S)


# ---------------------------------------------------------------- prepositional-phrase attachment
def pp_objects(tags: list[str], labels: list[str]) -> list[int]:
    """1-based indices of nouns introduced by a preposition (the words whose head decides PP attachment)."""
    return [i + 1 for i, l in enumerate(labels) if l in ("obl", "nmod")]


def pp_accuracy(pred_heads, sents) -> float:
    """Fraction of prepositional objects attached to the right head."""
    ok = tot = 0
    for ph, (_, tags, heads, labels) in zip(pred_heads, sents):
        for i in pp_objects(tags, labels):
            ok += ph[i - 1] == heads[i - 1]
            tot += 1
    return ok / tot


def attach_baseline(sent, rule: str) -> list[int]:
    """Gold heads except for prepositional objects, which go to the nearest preceding noun ('nearest',
    right association) or to the main verb ('verb')."""
    words, tags, heads, labels = sent
    out = list(heads)
    verb = heads.index(0) + 1
    for i in pp_objects(tags, labels):
        nouns = [j + 1 for j in range(i - 2) if tags[j] in ("NOUN", "PROPN", "PRON") and j + 1 > verb]
        out[i - 1] = nouns[-1] if (rule == "nearest" and nouns) else verb
    return out


def to_conllu(words, tags, heads, labels) -> str:
    """The sentence in CoNLL-U, the Universal Dependencies file format (10 tab-separated columns)."""
    return "\n".join(f"{i}\t{w}\t_\t{t}\t_\t_\t{h}\t{l}\t_\t_"
                     for i, (w, t, h, l) in enumerate(zip(words, tags, heads, labels), start=1))
