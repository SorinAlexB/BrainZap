"""Reference solutions for the chapter 12.12 exercises.

Exercise 1 (by hand). The prompt "task: first\\ninput: abc\\noutput: " has
31 characters and the response is "a" + <eos>, so the full sequence has 33
tokens, the input and label lists have 32 entries each, the first 30 labels
are IGNORE and 2 are trained (the "a" and the <eos>). Without masking all
32 labels are trained and the response contributes 2 / 32 = 6.25% of the loss.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from sft import EOS, IGNORE, SFTTokenizer, build_example, collate, format_prompt


ROLE_TAG = {"user": "user: ", "assistant": "bot: "}


def build_chat_example(tok: SFTTokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Exercise 2. Multi-turn chat: train only on assistant turns.

    Each message becomes "<role tag><content>\\n"; an assistant message ends
    with <eos> instead of the newline. Labels are IGNORE for every target token
    that belongs to a user turn or to a role tag, so the model learns to write
    assistant replies (and to end them) but never to imitate the user.
    """
    ids: list[int] = []
    trained: list[bool] = []
    for m in messages:
        tag = tok.encode(ROLE_TAG[m["role"]])
        ids += tag
        trained += [False] * len(tag)
        if m["role"] == "assistant":
            body = tok.encode(m["content"]) + [EOS]
            trained += [True] * len(body)
        else:
            body = tok.encode(m["content"] + "\n")
            trained += [False] * len(body)
        ids += body
    inputs = ids[:-1]
    labels = [t if keep else IGNORE for t, keep in zip(ids[1:], trained[1:])]
    return inputs, labels


def per_example_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Exercise 3. Average the token losses within each example, then over examples.

    The default (mean over all trained tokens in the batch) gives an example
    with a 6-token answer six times the weight of a 1-token answer; this
    version gives every example equal weight.
    """
    tok_loss = F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=IGNORE, reduction="none")
    mask = (labels != IGNORE).float()
    return ((tok_loss * mask).sum(1) / mask.sum(1).clamp(min=1)).mean()


@torch.no_grad()
def template_loss(model, tok: SFTTokenizer, examples) -> float:
    """Exercise 4. Mean loss on the template characters after the first one.

    Measures how well the model predicts the fixed template text ("task: ",
    "\\ninput: ", "\\noutput: ", minus the very first character), not the task
    name or the input letters. A model trained with
    prompt masking never received gradient for these positions.
    """
    total, count = 0.0, 0
    for ex in examples:
        prompt = format_prompt(ex)
        ids = tok.encode(prompt)
        logits = model(torch.tensor([ids[:-1]]))[0]
        logp = torch.log_softmax(logits, -1)
        task_start = len("task: ")
        task_end = task_start + len(ex.task)
        inp_start = task_end + len("\ninput: ")
        inp_end = inp_start + len(ex.input)
        template = [i for i in range(1, len(ids))
                    if not (task_start <= i < task_end or inp_start <= i < inp_end)]
        for i in template:
            total -= float(logp[i - 1, ids[i]])
            count += 1
    return total / count
