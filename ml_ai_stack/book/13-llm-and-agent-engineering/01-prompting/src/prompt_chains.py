"""A fake writer for prompt components and a small prompt-chain runner (chapter 13.1, Steps 8 and 9).

Like `FakeTriageModel` in prompting.py, the models here are deterministic stand-ins for a chat LLM. They take the same
message list as a chat API. Their behaviours are built in so that each effect can be measured; their numbers say
nothing about a real model.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable

from prompting import unit_hash

Message = dict[str, str]
JARGON = ("root cause", "rollback", "hotfix")
PLAIN = ("problem", "fix", "update")
SENTENCES = [
    "We are sorry about the trouble with your order.",
    "Our team found the {jargon_or_plain} and is working on the {plain_fix}.",
    "The expected time for the fix is {eta}.",
    "We will send one more message when it is done.",
    "Thank you for your patience while we work on this.",
    "If you need anything else, reply to this message at any time.",
]


# ---------------------------------------------------------------- the writer

@dataclass
class FakeWriter:
    """Writes a customer reply. It reacts to five prompt components, each in its own way:

    persona   "You are a support agent for NAME"  -> signs the reply "- NAME Support"
    context   a block "Context: eta=..., item=..." -> uses the stated expected time (otherwise says "soon")
    audience  "for a beginner"                     -> plain words (the default is technical words)
    tone      "formal" / "friendly"                -> "Dear customer," ... "Kind regards" / "Hi there," ... "Cheers"
    length    "at most N words"                    -> drops the last sentences until the body fits (default: six sentences)
    """

    calls: int = field(default=0, init=False)

    def __call__(self, messages: list[Message]) -> str:
        self.calls += 1
        text = " ".join(m["content"] for m in messages)
        low = text.lower()
        persona = re.search(r"you are a support agent for (\w+)", low)
        ctx = re.search(r"context:[^\n]*?eta=([\w ]+?)(?:[,.\n]|$)", low)
        eta = ctx.group(1).strip() if ctx else "soon"
        plain = "for a beginner" in low                    # without the cue the writer defaults to technical words
        body = [s.format(jargon_or_plain=(PLAIN if plain else JARGON)[0], plain_fix=(PLAIN if plain else JARGON)[1 if plain else 2],
                         eta=eta) for s in SENTENCES]
        limit = re.search(r"at most (\d+) words", low)
        if limit:
            n = int(limit.group(1))
            while len(body) > 1 and sum(len(s.split()) for s in body) > n:
                body.pop()
        greeting = {"formal": "Dear customer,", "friendly": "Hi there,"}
        closing = {"formal": "Kind regards", "friendly": "Cheers"}
        tone = "formal" if "formal" in low else "friendly" if "friendly" in low else None
        parts = ([greeting[tone]] if tone else []) + [" ".join(body)] + ([closing[tone]] if tone else [])
        if persona:
            parts.append(f"- {persona.group(1).capitalize()} Support")
        return "\n".join(parts)


COMPONENTS = {
    "persona": "You are a support agent for Acme.",
    "context": "Context: item=kettle, eta=two days.",
    "audience": "Write for a beginner.",
    "tone": "Use a formal tone.",
    "length": "Use at most 45 words in the body.",
}
TASK = "Write a short reply to a customer whose order has a problem."


def build_prompt(components: list[str]) -> list[Message]:
    system = " ".join(COMPONENTS[c] for c in ["persona"] if c in components)
    user = " ".join([TASK] + [COMPONENTS[c] for c in ["context", "audience", "tone", "length"] if c in components])
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def check_reply(reply: str) -> dict[str, bool]:
    """One measurable property per component."""
    lines = reply.split("\n")
    body = " ".join(l for l in lines if not l.startswith(("Dear", "Hi there", "Kind regards", "Cheers", "- ")))
    return {
        "persona": any(l.startswith("- Acme Support") for l in lines),
        "context": "two days" in reply,
        "audience": not any(j in reply for j in JARGON),                # plain words, as a beginner needs
        "tone": reply.startswith("Dear customer,") and "Kind regards" in reply,
        "length": len(body.split()) <= 45,
    }


# ---------------------------------------------------------------- chain of calls

def make_notes(n: int, seed: int = 0) -> list[tuple[str, dict[str, str]]]:
    """Messy case notes with a known order number, item and problem type."""
    rng = random.Random(seed)
    items = ["kettle", "lamp", "backpack", "headset", "blender"]
    problems = {
        "damaged": ["arrived cracked", "came broken", "was damaged on delivery"],
        "late": ["still has not arrived", "is two weeks late", "never showed up on time"],
        "wrong_item": ["was the wrong colour", "was not what I ordered", "was a different model"],
    }
    out = []
    for _ in range(n):
        order, item = str(rng.randint(1000, 9999)), rng.choice(items)
        kind = rng.choice(sorted(problems))
        text = rng.choice([f"Order {order}: the {item} {rng.choice(problems[kind])}.",
                           f"Customer wrote about the {item} (order #{order}); it {rng.choice(problems[kind])}."])
        out.append((text, {"order": order, "item": item, "kind": kind}))
    return out


@dataclass
class FakeChainModel:
    """A stand-in that follows numbered tasks, with two built-in weaknesses seen in real models:

    - when one prompt lists three or more numbered tasks it carries out only the first two (later ones are dropped);
    - with probability `error_rate` (decided by a hash of the note) it mis-copies the order number when extracting,
      unless the prompt says "copy the digits exactly".
    It also records the settings of each call and truncates replies to `max_tokens` words."""

    error_rate: float = 0.2
    log: list[dict] = field(default_factory=list)

    def __call__(self, messages: list[Message], max_tokens: int = 200, temperature: float = 0.0) -> str:
        prompt = messages[-1]["content"]
        note = re.search(r"<note>(.*?)</note>", prompt, re.S).group(1) if "<note>" in prompt else ""
        tasks = re.findall(r"^\d+\.\s*(.+)$", prompt, re.M) or [prompt.split("\n")[0]]
        todo = tasks[:2] if len(tasks) >= 3 else tasks
        outputs = []
        for t in todo:
            tl = t.lower()
            if "extract" in tl:
                order = re.search(r"\d{4}", note)
                digits = order.group(0) if order else ""
                if digits and "copy the digits exactly" not in prompt.lower() and unit_hash("x" + note) < self.error_rate:
                    digits = digits[::-1]                                          # the planted mistake
                item = next((i for i in ("kettle", "lamp", "backpack", "headset", "blender") if i in note), "")
                outputs.append(f"order={digits}; item={item}")
            elif "classify" in tl:
                if re.search(r"crack|broke|damag", note):
                    kind = "damaged"
                elif re.search(r"late|arrived|show", note) and not re.search(r"cracked|broken", note):
                    kind = "late"
                else:
                    kind = "wrong_item"
                outputs.append(f"kind={kind}")
            elif "urgent" in tl:
                outputs.append("urgency=high" if re.search(r"two weeks|never", note) else "urgency=normal")
            elif "reply" in tl or "write" in tl:
                facts = re.search(r"facts: (.*)", prompt)
                outputs.append("Reply: " + (f"About order {re.search(r'order=(\d+)', facts.group(1)).group(1)}, " if facts and "order=" in facts.group(1) else "")
                               + "we are sorry and will fix it." + (" Marked urgent." if facts and "urgency=high" in facts.group(1) else ""))
        text = "\n".join(outputs)
        self.log.append({"max_tokens": max_tokens, "temperature": temperature, "tasks": len(tasks), "done": len(todo)})
        return " ".join(text.split(" ")[:max_tokens]) if max_tokens < len(text.split(" ")) else text


@dataclass
class Link:
    """One step of a chain: how to build its prompt from earlier outputs, and its own call settings."""
    name: str
    build: Callable[[dict], str]
    max_tokens: int = 100
    temperature: float = 0.0


def run_chain(model: FakeChainModel, links: list[Link], note: str) -> dict[str, str]:
    """Run the links in order. Each link sees `note` and every earlier output; all outputs are kept."""
    state = {"note": note}
    for link in links:
        state[link.name] = model([{"role": "user", "content": link.build(state)}], link.max_tokens, link.temperature)
    return state


def run_parallel_then_merge(model: FakeChainModel, parallel: list[Link], merge: Link, state: dict[str, str]) -> dict[str, str]:
    """Links that read only `state` as it stands run independently (they could run at the same time; here one after
    another so the output is repeatable), then one merge link reads all their outputs. Returns a new state."""
    state = dict(state)
    snapshot = dict(state)
    for link in parallel:
        state[link.name] = model([{"role": "user", "content": link.build(snapshot)}], link.max_tokens, link.temperature)
    state[merge.name] = model([{"role": "user", "content": merge.build(state)}], merge.max_tokens, merge.temperature)
    return state


def validated_extract(model: FakeChainModel, note: str) -> dict[str, str]:
    """Extraction followed by a validation link: the extracted order number must literally occur in the note. If not,
    the extraction is repeated once with a stricter instruction."""
    first = model([{"role": "user", "content": f"1. Extract the order number and item.\n<note>{note}</note>"}], 40, 0.0)
    order = re.search(r"order=(\d+)", first).group(1)
    valid = order in note
    if valid:
        return {"extract": first, "validated": "ok", "retries": "0"}
    second = model([{"role": "user", "content": f"1. Extract the order number and item. Copy the digits exactly.\n<note>{note}</note>"}], 40, 0.0)
    return {"extract": second, "validated": "retried", "retries": "1"}
