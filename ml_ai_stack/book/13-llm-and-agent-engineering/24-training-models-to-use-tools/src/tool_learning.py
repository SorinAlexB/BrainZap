"""Teach a tiny GPT to call a calculator: trace format, executor, Toolformer-style filtering,
loss masking of tool output, and rejection-sampling fine-tuning. Chapter 13.24."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12-llms" / "07-gpt-from-scratch" / "src"))
from gpt_scratch import GPT, GPTConfig  # noqa: E402

CALL, RES, END, EOS = "[", "|", "]", "\n"
CHARS = "0123456789+*=E" + CALL + RES + END + EOS
STOI = {c: i for i, c in enumerate(CHARS)}
CTX = 32


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids) -> str:
    return "".join(CHARS[int(i)] for i in ids)


# ---------------------------------------------------------------- tasks and traces
def make_questions(n: int, seed: int, hard_frac: float = 0.5) -> list[tuple[str, int, str]]:
    """(question, answer, kind). Easy: one-digit addition. Hard: two-digit multiplication."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if rng.random() < hard_frac:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            out.append((f"{a}*{b}=", a * b, "hard"))
        else:
            a, b = rng.randint(0, 9), rng.randint(0, 9)
            out.append((f"{a}+{b}=", a + b, "easy"))
    return out


def direct_trace(q: str, ans: int) -> str:
    return f"{q}{ans}{EOS}"


def tool_trace(q: str, ans: int) -> str:
    """The question, a call with the expression, the tool's result, then the answer."""
    expr = q[:-1]
    return f"{q}{CALL}{expr}{RES}{calculator(expr)}{END}{ans}{EOS}"


def calculator(expr: str) -> str:
    """The tool: sums of products of non-negative integers, such as 12*3+4. Anything else returns "E",
    an error string the model sees in place of a result."""
    if not expr or any(c not in "0123456789+*" for c in expr):
        return "E"
    total = 0
    for term in expr.split("+"):
        factors = term.split("*")
        if any(f == "" for f in factors):
            return "E"
        prod = 1
        for f in factors:
            prod *= int(f)
        total += prod
    return str(total)


# ---------------------------------------------------------------- training
def loss_mask(trace: str, mask_tool_output: bool = True, mask_question: bool = True) -> list[float]:
    """Weight per *target* position (target i is character i+1). 0 for question characters and, if asked,
    for the tool's result (between RES and END), which the environment writes, not the model."""
    w = []
    q_end = trace.index("=")
    inside = False
    for i in range(1, len(trace)):
        c, prev = trace[i], trace[i - 1]
        if prev == RES:
            inside = True
        if c == END:
            inside = False
        weight = 1.0
        if mask_question and i <= q_end:
            weight = 0.0
        if mask_tool_output and inside:
            weight = 0.0
        w.append(weight)
    return w


def batchify(traces: list[str], mask_tool_output: bool = True):
    T = max(len(t) for t in traces) - 1
    x = torch.zeros(len(traces), T, dtype=torch.long)
    y = torch.zeros(len(traces), T, dtype=torch.long)
    w = torch.zeros(len(traces), T)
    for i, t in enumerate(traces):
        ids = encode(t)
        x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, :len(ids) - 1] = torch.tensor(ids[1:])
        w[i, :len(ids) - 1] = torch.tensor(loss_mask(t, mask_tool_output))
    return x, y, w


def new_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=len(CHARS), context_length=CTX, d_model=64, n_heads=4, n_layers=2))


def train_on(model: GPT, traces: list[str], steps: int, lr: float = 3e-3, batch: int = 64, seed: int = 0,
             mask_tool_output: bool = True) -> GPT:
    """Weighted next-character cross-entropy on random mini-batches of traces."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for _ in range(steps):
        x, y, w = batchify(rng.choices(traces, k=batch), mask_tool_output)
        logits, _ = model(x)
        nll = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        loss = (nll * w.flatten()).sum() / w.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model


# ---------------------------------------------------------------- inference with an executor
@torch.no_grad()
def run(model: GPT, questions: list[str], use_tool: bool = True, temperature: float = 0.0,
        seed: int = 0, max_len: int = CTX) -> list[str]:
    """Generate each trace. When the model writes RES and `use_tool` is True, the executor evaluates the text
    after the last CALL and writes the result and END; the model then continues. Batched, one char per step."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    seqs = [list(q) for q in questions]
    done = [False] * len(seqs)
    while not all(done):
        active = [i for i, d in enumerate(done) if not d]
        L = max(len(seqs[i]) for i in active)
        x = torch.zeros(len(active), L, dtype=torch.long)
        lens = []
        for r, i in enumerate(active):
            ids = encode("".join(seqs[i]))
            x[r, :len(ids)] = torch.tensor(ids)
            lens.append(len(ids))
        logits, _ = model(x)
        last = logits[torch.arange(len(active)), torch.tensor(lens) - 1]
        if temperature == 0:
            nxt = last.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(last / temperature, -1), 1, generator=g).squeeze(1)
        for r, i in enumerate(active):
            c = CHARS[int(nxt[r])]
            seqs[i].append(c)
            if c == RES and use_tool:
                s = "".join(seqs[i])
                expr = s[s.rfind(CALL) + 1:-1] if CALL in s else ""
                seqs[i].extend(calculator(expr) + END)
            if c == EOS or len(seqs[i]) >= max_len - 1:
                done[i] = True
    return ["".join(s) for s in seqs]


def final_answer(trace: str) -> str:
    """The characters after the last END (or after '=' if no call), up to EOS."""
    body = trace.split(EOS)[0]
    tail = body[body.rfind(END) + 1:] if END in body else body[body.index("=") + 1:]
    return tail


def made_call(trace: str) -> bool:
    return CALL in trace.split(EOS)[0]


def valid_call(trace: str) -> bool:
    """A call is valid if it is closed by RES and its expression is accepted by the calculator."""
    body = trace.split(EOS)[0]
    if CALL not in body:
        return True
    seg = body[body.index(CALL) + 1:]
    return RES in seg and calculator(seg[:seg.index(RES)]) != "E"


def evaluate(model: GPT, qs: list[tuple[str, int, str]], use_tool: bool = True) -> dict[str, dict[str, float]]:
    """Accuracy, call rate and valid-call rate, per kind of question."""
    traces = run(model, [q for q, _, _ in qs], use_tool=use_tool)
    out = {}
    for kind in ("easy", "hard"):
        idx = [i for i, (_, _, k) in enumerate(qs) if k == kind]
        if not idx:
            continue
        acc = sum(final_answer(traces[i]) == str(qs[i][1]) for i in idx) / len(idx)
        calls = sum(made_call(traces[i]) for i in idx) / len(idx)
        valid = sum(valid_call(traces[i]) for i in idx) / len(idx)
        out[kind] = {"accuracy": round(acc, 3), "call_rate": round(calls, 3), "valid_calls": round(valid, 3)}
    return out


# ---------------------------------------------------------------- Toolformer-style filtering
@torch.no_grad()
def answer_loss(model: GPT, prefix: str, answer: str) -> float:
    """Summed cross-entropy of the answer characters (and EOS) given the prefix."""
    model.eval()
    ids = encode(prefix + answer + EOS)
    x = torch.tensor([ids[:-1]])
    logits, _ = model(x)
    logp = torch.log_softmax(logits[0], -1)
    start = len(prefix) - 1
    return -sum(logp[start + j, ids[start + j + 1]].item() for j in range(len(answer) + 1))


def toolformer_filter(model: GPT, qs: list[tuple[str, int, str]], tau: float) -> tuple[list[str], list[float]]:
    """Keep a call for an example only if putting the call and its result before the answer lowers the
    answer's loss by at least tau nats; otherwise keep the plain trace. Returns traces and the reductions."""
    traces, gains = [], []
    for q, a, _ in qs:
        expr = q[:-1]
        with_call = f"{q}{CALL}{expr}{RES}{calculator(expr)}{END}"
        gain = answer_loss(model, q, str(a)) - answer_loss(model, with_call, str(a))
        gains.append(gain)
        traces.append(tool_trace(q, a) if gain >= tau else direct_trace(q, a))
    return traces, gains


# ---------------------------------------------------------------- rejection-sampling fine-tuning
def rejection_sample(model: GPT, qs: list[tuple[str, int, str]], k: int, temperature: float = 1.0,
                     seed: int = 0) -> list[str]:
    """Sample k traces per question with the executor in the loop and keep those whose final answer is right.
    The kept traces become new training data (expert iteration / STaR-style self-training)."""
    prompts = [q for q, _, _ in qs for _ in range(k)]
    answers = [a for _, a, _ in qs for _ in range(k)]
    traces = run(model, prompts, use_tool=True, temperature=temperature, seed=seed)
    return [t.split(EOS)[0] + EOS for t, a in zip(traces, answers) if final_answer(t) == str(a) and valid_call(t)]


# ---------------------------------------------------------------- chat-format records
def to_chat_record(q: str, ans: int, call: bool) -> dict:
    """The same example in the messages format most fine-tuning services and open-source trainers accept:
    a user turn, an assistant turn with a tool call, a tool turn with the result, and the final answer."""
    msgs = [{"role": "user", "content": f"What is {q[:-1]}?"}]
    if call:
        expr = q[:-1]
        msgs += [{"role": "assistant", "content": None,
                  "tool_calls": [{"id": "call_1", "type": "function",
                                  "function": {"name": "calculator", "arguments": f'{{"expression": "{expr}"}}'}}]},
                 {"role": "tool", "tool_call_id": "call_1", "content": calculator(expr)}]
    msgs.append({"role": "assistant", "content": str(ans)})
    return {"messages": msgs}


CHAT_SCHEMA = {
    "type": "object", "required": ["messages"],
    "properties": {"messages": {"type": "array", "minItems": 2, "items": {
        "type": "object", "required": ["role"],
        "properties": {"role": {"enum": ["system", "user", "assistant", "tool"]},
                       "content": {"type": ["string", "null"]},
                       "tool_call_id": {"type": "string"},
                       "tool_calls": {"type": "array", "items": {
                           "type": "object", "required": ["id", "type", "function"],
                           "properties": {"function": {"type": "object", "required": ["name", "arguments"]}}}}}}}}}
