"""Why SFT on unknown facts can teach a model to hallucinate (chapter 12.12, Step 6).

A fact world: random four-letter names, each with one true answer letter in a-h. The base model reads
statements about the known facts A only. SFT then teaches the question-and-answer format. Facts B are
unknown to the base model, facts C are held out of everything and measure what the model does when it
does not know.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from sft import EOS, Example, SFTTokenizer, collate, format_prompt, masked_lm_loss, build_example
from sft_gpt import GPTConfig, TinyGPT, train_lm

ANSWERS = "abcdefgh"
IDK = "idk"


@dataclass
class FactWorld:
    known: dict[str, str]     # A: in the pretraining statements
    unknown: dict[str, str]   # B: used in SFT, never seen in pretraining
    held_out: dict[str, str]  # C: never seen anywhere


def make_fact_world(n_each: int = 40, seed: int = 0) -> FactWorld:
    rng = random.Random(seed)
    names: set[str] = set()
    while len(names) < 3 * n_each:
        names.add("".join(rng.choice("ijklmnopqrstuvwxyz") for _ in range(4)))
    names_list = sorted(names)
    rng.shuffle(names_list)
    facts = {n: rng.choice(ANSWERS) for n in names_list}
    items = list(facts.items())
    return FactWorld(dict(items[:n_each]), dict(items[n_each:2 * n_each]), dict(items[2 * n_each:]))


def pretraining_text(known: dict[str, str], repeats: int = 30, seed: int = 0) -> str:
    """Raw statements 'fact <name> is <letter>' about the known facts, shuffled, repeated."""
    rng = random.Random(seed)
    lines = [f"fact {n} is {a}\n" for n, a in known.items()] * repeats
    rng.shuffle(lines)
    return "".join(lines)


def qa_example(name: str, answer: str) -> Example:
    return Example("who", name, answer)


def sft_set(world: FactWorld, recipe: str) -> list[Example]:
    """'force': answer every question truthfully, including the facts the base model never saw.
    'abstain': the unknown facts are answered with "idk" instead."""
    data = [qa_example(n, a) for n, a in world.known.items()]
    if recipe == "force":
        data += [qa_example(n, a) for n, a in world.unknown.items()]
    elif recipe == "abstain":
        data += [qa_example(n, IDK) for n in world.unknown]
    else:
        raise ValueError(recipe)
    return data


def train_base(tok: SFTTokenizer, world: FactWorld, steps: int = 600, seed: int = 0) -> TinyGPT:
    torch.manual_seed(seed)
    model = TinyGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=48))
    data = torch.tensor(tok.encode(pretraining_text(world.known)))
    train_lm(model, data, steps=steps, batch_size=32, lr=3e-3, seed=seed)
    return model


def sft(model: TinyGPT, tok: SFTTokenizer, data: list[Example], steps: int = 300, lr: float = 1e-3,
        seed: int = 0) -> TinyGPT:
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        X, Y = collate([build_example(tok, rng.choice(data)) for _ in range(32)])
        loss = masked_lm_loss(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def answer(model: TinyGPT, tok: SFTTokenizer, name: str, max_new: int = 4) -> str:
    ids = tok.encode(format_prompt(qa_example(name, "")))
    start = len(ids)
    for _ in range(max_new):
        nxt = int(model(torch.tensor([ids]))[0, -1].argmax())
        ids.append(nxt)
        if nxt == EOS:
            break
    return tok.decode(ids[start:])


def outcome_rates(model: TinyGPT, tok: SFTTokenizer, facts: dict[str, str]) -> dict[str, float]:
    """Share of questions answered correctly, with "idk", or confidently wrong."""
    got = [(answer(model, tok, n), a) for n, a in facts.items()]
    n = len(got)
    return {"correct": sum(g == a for g, a in got) / n,
            "idk": sum(g == IDK for g, _ in got) / n,
            "confident_wrong": sum(g != IDK and g != a for g, a in got) / n}


# ---- snowballing: an early wrong token conditions everything after it ----

def code_of(c: str) -> str:
    """The letter that must follow c in a two-step answer: a fixed shift by 3 inside a-h."""
    return ANSWERS[(ANSWERS.index(c) + 3) % len(ANSWERS)]


def two_step_set(facts: dict[str, str]) -> list[Example]:
    """Answers of the form <letter><code of that letter>, the second token being a consequence of the first."""
    return [qa_example(n, a + code_of(a)) for n, a in facts.items()]


@torch.no_grad()
def next_after(model: TinyGPT, tok: SFTTokenizer, name: str, forced_prefix: str) -> str:
    """The model's next character after the prompt and a teacher-forced start of the answer."""
    ids = tok.encode(format_prompt(qa_example(name, "")) + forced_prefix)
    return tok.itos[int(model(torch.tensor([ids]))[0, -1].argmax())]


def snowball_rates(model: TinyGPT, tok: SFTTokenizer, facts: dict[str, str]) -> dict[str, float]:
    """Second-token behaviour with the true first token versus an injected wrong one."""
    n = len(facts)
    clean = injected_consistent = injected_correct = 0
    for name, c in facts.items():
        wrong = ANSWERS[(ANSWERS.index(c) + 1) % len(ANSWERS)]
        clean += next_after(model, tok, name, c) == code_of(c)
        out = next_after(model, tok, name, wrong)
        injected_consistent += out == code_of(wrong)
        injected_correct += out == code_of(c)
    return {"second_correct_clean": clean / n, "second_follows_wrong_prefix": injected_consistent / n,
            "second_correct_after_injection": injected_correct / n}
