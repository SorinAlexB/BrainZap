"""Machine translation from scratch: a synthetic language pair with reordering, agreement and an ambiguous
word, IBM Model 1 word alignment by EM, a Transformer encoder-decoder, greedy and beam search with length
normalisation, BLEU and chrF implemented from their definitions, and back-translation for low-resource
training. Chapter 10.15."""
from __future__ import annotations

import math
import random
import warnings
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn

warnings.filterwarnings("ignore", message=".*nested tensors.*")

# ---------------------------------------------------------------- the language pair
NOUNS = {  # English: (stem, gender)
    "dog": ("can", "m"), "cat": ("gat", "f"), "bird": ("av", "f"), "farmer": ("granjer", "m"),
    "child": ("nin", "m"), "teacher": ("maestr", "f"), "horse": ("caval", "m"), "apple": ("mel", "f"),
    "book": ("libr", "m"), "river": ("flum", "m"), "house": ("cas", "f"), "light": ("luz", "f"),
    "friend": ("amic", "m"), "song": ("canzon", "f"), "boat": ("barc", "f"), "king": ("re", "m"),
}
ADJS = {"big": "grand", "small": "petit", "red": "ross", "old": "vecchi", "happy": "felic", "light": "lev",
        "quiet": "tranquil", "green": "verd"}
VERBS = {"sees": "ved", "likes": "am", "finds": "trov", "follows": "segu", "carries": "port", "paints": "pint",
         "hears": "sent", "helps": "aiut"}
PLURAL_VERB = {v: v[:-1] if not v.endswith("ies") else v[:-3] + "y" for v in VERBS}
DETS = {"the": "def", "a": "indef"}
ARTICLE = {("def", "m", "sg"): "lo", ("def", "f", "sg"): "la", ("def", "m", "pl"): "los",
           ("def", "f", "pl"): "las", ("indef", "m", "sg"): "un", ("indef", "f", "sg"): "una",
           ("indef", "m", "pl"): "unos", ("indef", "f", "pl"): "unas"}


def noun_phrase(rng: random.Random):
    """English tokens, target tokens, and for each target token the index of its English source token."""
    det = rng.choice(list(DETS))
    noun = rng.choice(list(NOUNS))
    number = "pl" if rng.random() < 0.35 else "sg"
    adjs = rng.sample(list(ADJS), rng.choice([0, 0, 1, 1, 2]))
    if number == "pl" and det == "a":
        det = "the"
    stem, g = NOUNS[noun]
    en = [det] + adjs + [noun + ("s" if number == "pl" else "")]
    tgt = [ARTICLE[(DETS[det], g, number)], stem + ("o" if g == "m" else "a") + ("i" if number == "pl" else "")]
    align = [0, len(en) - 1]
    for k, a in enumerate(adjs):           # adjectives follow the noun and agree in gender
        tgt.append(ADJS[a] + ("o" if g == "m" else "a"))
        align.append(1 + k)
    return en, tgt, align, number


def make_pair(rng: random.Random):
    """English SVO -> target SOV, with gender and number agreement. Returns (src, tgt, alignment) where
    alignment[j] is the source position of target token j."""
    s_en, s_tg, s_al, number = noun_phrase(rng)
    o_en, o_tg, o_al, _ = noun_phrase(rng)
    verb = rng.choice(list(VERBS))
    v_en = verb if number == "sg" else PLURAL_VERB[verb]
    src = s_en + [v_en] + o_en
    v_pos = len(s_en)
    tgt = s_tg + o_tg + [VERBS[verb] + ("et" if number == "sg" else "an")]
    align = s_al + [v_pos + 1 + a for a in o_al] + [v_pos]
    return src, tgt, align


def make_corpus(n: int, seed: int = 0):
    rng = random.Random(seed)
    return [make_pair(rng) for _ in range(n)]


# ---------------------------------------------------------------- IBM Model 1
def ibm_model1(pairs: list[tuple[list[str], list[str]]], iters: int = 10):
    """EM for t(f | e), the probability that English word e translates to target word f, with a NULL source
    word. E-step: share each target word among the source words in proportion to t; M-step: renormalise."""
    t = defaultdict(lambda: 1.0)
    for _ in range(iters):
        count = defaultdict(float)
        total = defaultdict(float)
        for e_sent, f_sent in pairs:
            es = ["<null>"] + e_sent
            for f in f_sent:
                z = sum(t[(f, e)] for e in es)
                for e in es:
                    c = t[(f, e)] / z
                    count[(f, e)] += c
                    total[e] += c
        t = defaultdict(float, {k: v / total[k[1]] for k, v in count.items()})
    return t


def align_model1(t, e_sent, f_sent) -> list[int]:
    """Viterbi alignment under Model 1: each target word links to its most probable source word
    (-1 for NULL)."""
    es = ["<null>"] + e_sent
    return [int(np.argmax([t[(f, e)] for e in es])) - 1 for f in f_sent]


def alignment_accuracy(pred: list[list[int]], gold: list[list[int]]) -> float:
    ok = sum(p == g for ps, gs in zip(pred, gold) for p, g in zip(ps, gs))
    return ok / sum(len(g) for g in gold)


# ---------------------------------------------------------------- vocabularies and the model
PAD, BOS, EOS, UNK = 0, 1, 2, 3


class Vocab:
    def __init__(self, sents):
        words = sorted({w for s in sents for w in s})
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, s, add_bos=False):
        ids = [self.stoi.get(w, UNK) for w in s] + [EOS]
        return [BOS] + ids if add_bos else ids

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i not in (PAD, BOS):
                out.append(self.itos[i])
        return out

    def __len__(self):
        return len(self.itos)


def pad(seqs, length=None):
    L = length or max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (L - len(s)) for s in seqs])


class Seq2Seq(nn.Module):
    """A small Transformer encoder-decoder with learned positional embeddings."""

    def __init__(self, n_src: int, n_tgt: int, d: int = 64, heads: int = 4, layers: int = 2, max_len: int = 32):
        super().__init__()
        self.src_emb = nn.Embedding(n_src, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(n_tgt, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.tf = nn.Transformer(d, heads, layers, layers, dim_feedforward=4 * d, dropout=0.1, batch_first=True)
        self.out = nn.Linear(d, n_tgt)
        self.d = d

    def embed(self, emb, x):
        return emb(x) * math.sqrt(self.d) + self.pos(torch.arange(x.shape[1]))[None]

    def encode(self, src):
        return self.tf.encoder(self.embed(self.src_emb, src), src_key_padding_mask=src == PAD)

    def decode(self, memory, src, tgt_in):
        L = tgt_in.shape[1]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
        h = self.tf.decoder(self.embed(self.tgt_emb, tgt_in), memory, tgt_mask=causal,
                            tgt_key_padding_mask=tgt_in == PAD, memory_key_padding_mask=src == PAD)
        return self.out(h)

    def forward(self, src, tgt_in):
        return self.decode(self.encode(src), src, tgt_in)


def train_mt(pairs, sv: Vocab, tv: Vocab, epochs: int = 12, batch: int = 64, lr: float = 2e-3, seed: int = 0,
             label_smoothing: float = 0.1) -> Seq2Seq:
    """Teacher forcing: the decoder sees the gold prefix and predicts the next token; cross-entropy with
    label smoothing, Adam with a short warm-up."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Seq2Seq(len(sv), len(tv))
    opt = torch.optim.Adam(model.parameters(), lr, betas=(0.9, 0.98))
    steps = epochs * math.ceil(len(pairs) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.05, 1 - s / steps))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=label_smoothing)
    data = list(pairs)
    for _ in range(epochs):
        rng.shuffle(data)
        model.train()
        for i in range(0, len(data), batch):
            b = data[i:i + batch]
            src = pad([sv.encode(s) for s, *_ in b])
            tgt = pad([tv.encode(t, add_bos=True) for _, t, *_ in b])
            logits = model(src, tgt[:, :-1])
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.no_grad()
def greedy_decode(model: Seq2Seq, src_ids: list[list[int]], max_len: int = 24) -> list[list[int]]:
    src = pad(src_ids)
    mem = model.encode(src)
    out = torch.full((len(src_ids), 1), BOS)
    done = torch.zeros(len(src_ids), dtype=torch.bool)
    for _ in range(max_len):
        nxt = model.decode(mem, src, out)[:, -1].argmax(-1)
        nxt[done] = PAD
        out = torch.cat([out, nxt[:, None]], 1)
        done |= nxt == EOS
        if done.all():
            break
    return [o[1:].tolist() for o in out]


@torch.no_grad()
def beam_decode(model: Seq2Seq, src: list[int], beam: int = 4, max_len: int = 24, alpha: float = 0.6,
                return_all: bool = False):
    """Beam search: keep the `beam` best partial translations by total log-probability; finished hypotheses
    are ranked by log p / length^alpha (alpha = 0: no normalisation, which favours short outputs)."""
    s = pad([src])
    mem = model.encode(s)
    beams = [([BOS], 0.0)]
    finished = []
    for _ in range(max_len):
        seqs = torch.tensor([b[0] for b in beams])
        logp = model.decode(mem.expand(len(beams), -1, -1), s.expand(len(beams), -1), seqs)[:, -1].log_softmax(-1)
        cand = []
        for k, (seq, score) in enumerate(beams):
            top = torch.topk(logp[k], beam)
            for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((seq + [idx], score + lp))
        cand.sort(key=lambda c: -c[1])
        beams = []
        for seq, score in cand:
            if seq[-1] == EOS:
                finished.append((seq, score))
            else:
                beams.append((seq, score))
            if len(beams) == beam:
                break
        if len(finished) >= beam or not beams:
            break
    finished = finished or beams
    ranked = sorted(finished, key=lambda c: -c[1] / (len(c[0]) - 1) ** alpha)
    if return_all:
        return ranked
    return ranked[0][0][1:]


# ---------------------------------------------------------------- metrics
def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(hyps: list[list[str]], refs: list[list[str]], max_n: int = 4) -> float:
    """Papineni et al.: geometric mean of clipped n-gram precisions (n = 1..4) over the whole corpus, times
    a brevity penalty exp(1 - r / c) when the hypotheses are shorter than the references. 0 to 100."""
    match = [0] * max_n
    total = [0] * max_n
    c = r = 0
    for h, ref in zip(hyps, refs):
        c += len(h)
        r += len(ref)
        for n in range(1, max_n + 1):
            hn, rn = ngrams(h, n), ngrams(ref, n)
            match[n - 1] += sum(min(v, rn[g]) for g, v in hn.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    if min(match) == 0:
        return 0.0
    logp = sum(math.log(m / t) for m, t in zip(match, total)) / max_n
    bp = 1.0 if c > r else math.exp(1 - r / max(c, 1))
    return 100 * bp * math.exp(logp)


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (Popović 2015): average character n-gram precision and recall over
    n = 1..6, combined with recall weighted beta times as much. Spaces are removed. 0 to 100."""
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, n + 1):
        hn, rn = ngrams(list(h), k), ngrams(list(r), k)
        m = sum(min(v, rn[g]) for g, v in hn.items())
        if sum(hn.values()):
            ps.append(m / sum(hn.values()))
        if sum(rn.values()):
            rs.append(m / sum(rn.values()))
    p = np.mean(ps) if ps else 0.0
    rc = np.mean(rs) if rs else 0.0
    if p + rc == 0:
        return 0.0
    return float(100 * (1 + beta ** 2) * p * rc / (beta ** 2 * p + rc))


def translate(model, sv, tv, sents, beam: int = 0, alpha: float = 0.6):
    ids = [sv.encode(s) for s in sents]
    if beam:
        return [tv.decode(beam_decode(model, x, beam=beam, alpha=alpha)) for x in ids]
    return [tv.decode(o) for o in greedy_decode(model, ids)]
