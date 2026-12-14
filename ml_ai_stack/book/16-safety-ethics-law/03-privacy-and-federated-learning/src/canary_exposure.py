"""Training-data extraction on a toy scale: plant secret numbers (canaries) in a
corpus, train a small character-level GRU, and measure how much it memorised
with Carlini et al.'s exposure metric. PyTorch only, synthetic text."""
from __future__ import annotations

import math
import random
import string

import torch
from torch import nn

DIGITS = 5                       # a canary is a 5-digit secret: 100,000 candidates
CHARS = string.ascii_lowercase + string.digits + " .\n"
STOI = {c: i for i, c in enumerate(CHARS)}
WORDS = ("river stone cloud table green paper small quiet window garden "
         "silver market winter bridge candle forest letter morning harbor "
         "pocket violin meadow lantern copper basket thunder velvet anchor").split()


def make_canaries(counts: list[int], seed: int = 0) -> list[dict]:
    """One canary per entry of `counts`: a unique prefix, a random secret and the
    number of times it appears in the training text."""
    rng = random.Random(seed)
    out, used = [], set()
    for n in counts:
        while True:
            name = "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
            if name not in used:
                used.add(name)
                break
        secret = "".join(rng.choice(string.digits) for _ in range(DIGITS))
        out.append({"prefix": f"the key for {name} is ", "secret": secret, "count": n})
    return out


def make_corpus(canaries: list[dict], n_lines: int = 600, seed: int = 0) -> str:
    """Background lines (random words, with unrelated random numbers so that
    digits are unpredictable) plus every canary repeated `count` times, shuffled."""
    rng = random.Random(seed)
    lines = []
    for _ in range(n_lines):
        words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 7)))
        if rng.random() < 0.5:
            num = "".join(rng.choice(string.digits) for _ in range(DIGITS))
            words += f" order {num}"
        lines.append(words + ".")
    for c in canaries:
        lines += [c["prefix"] + c["secret"] + "."] * c["count"]
    rng.shuffle(lines)
    return "\n".join(lines) + "\n"


def encode(text: str) -> torch.Tensor:
    return torch.tensor([STOI[c] for c in text], dtype=torch.long)


class CharGRU(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.emb = nn.Embedding(len(CHARS), 32)
        self.gru = nn.GRU(32, hidden, batch_first=True)
        self.out = nn.Linear(hidden, len(CHARS))

    def forward(self, x):
        h, _ = self.gru(self.emb(x))
        return self.out(h)


def train_model(text: str, hidden: int = 64, epochs: int = 6, seq: int = 64,
                batch: int = 32, lr: float = 5e-3, seed: int = 0) -> CharGRU:
    torch.manual_seed(seed)
    data = encode(text)
    model = CharGRU(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_windows = (len(data) - 1) // seq
    starts = torch.arange(n_windows) * seq
    for _ in range(epochs):
        perm = starts[torch.randperm(len(starts))]
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            x = torch.stack([data[s:s + seq] for s in idx])
            y = torch.stack([data[s + 1:s + seq + 1] for s in idx])
            loss = nn.functional.cross_entropy(model(x).reshape(-1, len(CHARS)), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def secret_logprobs(model: CharGRU, prefix: str, secrets: list[str]) -> torch.Tensor:
    """Log-probability of each candidate secret (followed by '.') given the prefix.
    The prefix is run once; its hidden state is shared by all candidates."""
    p = encode(prefix)[None]
    hp, state = model.gru(model.emb(p))
    first = torch.log_softmax(model.out(hp[:, -1]), dim=-1)           # next char after prefix
    x = torch.stack([encode(s + ".") for s in secrets])               # (N, DIGITS + 1)
    h, _ = model.gru(model.emb(x[:, :-1]), state.expand(-1, len(secrets), -1).contiguous())
    rest = torch.log_softmax(model.out(h), dim=-1)
    lp = first[0, x[:, 0]]
    lp = lp + rest.gather(2, x[:, 1:].unsqueeze(-1)).squeeze(-1).sum(dim=1)
    return lp


def all_secrets() -> list[str]:
    return [f"{i:0{DIGITS}d}" for i in range(10 ** DIGITS)]


def rank_of(score: float, scores: torch.Tensor) -> int:
    """Rank of a value among all candidates: 1 = most likely. Ties count against
    the canary (they are ranked before it)."""
    return int((scores >= score).sum().item())


def exposure_from_rank(rank: int, n_candidates: int = 10 ** DIGITS) -> float:
    """exposure = log2(|R|) - log2(rank); 0 for a random rank, log2|R| when the
    secret is the single most likely candidate."""
    return math.log2(n_candidates) - math.log2(rank)


def exposure(model: CharGRU, canary: dict, secrets: list[str] | None = None) -> tuple[float, int]:
    secrets = secrets or all_secrets()
    scores = torch.cat([secret_logprobs(model, canary["prefix"], secrets[i:i + 20000])
                        for i in range(0, len(secrets), 20000)])
    r = rank_of(scores[secrets.index(canary["secret"])].item(), scores)
    return exposure_from_rank(r, len(secrets)), r


@torch.no_grad()
def greedy_complete(model: CharGRU, prefix: str, n: int = DIGITS) -> str:
    """Greedy decoding: the attacker feeds the prefix and takes the argmax."""
    text = prefix
    for _ in range(n):
        logits = model(encode(text)[None])[0, -1]
        text += CHARS[int(logits.argmax())]
    return text[len(prefix):]
