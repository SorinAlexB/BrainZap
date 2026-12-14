"""Capstone for chapter 13.15: a RAG agent with tools, and an eval suite for it.

It wires together code from earlier chapters of this part:

- 13.4  documents, paragraph chunks, TF-IDF retriever, one-shot reader (`FakeReader`)
- 13.7  the ReAct agent loop with guards (`run_agent`) and its trace
- 13.13 bootstrap intervals, paired comparison, regression gate, trajectory metrics

`FakeRagAgentModel` is a deterministic STAND-IN for an LLM: a hand-written policy
that knows five question shapes and the exact phrasing of this small corpus. It is
not a language model. What the chapter teaches is everything around it: the tools,
the loop, and above all how to measure the whole system.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

_PART = Path(__file__).resolve().parents[2]
for _chapter in ("04-retrieval-augmented-generation", "07-the-agent-loop", "13-evaluating-agents"):
    sys.path.insert(0, str(_PART / _chapter / "src"))

from agent_loop import AgentResult, AgentTool, calculate, parse_reply, run_agent, to_eval_trace  # noqa: E402
from llm_evals import bootstrap_ci, regression_gate, trajectory_metrics  # noqa: E402
from rag_pipeline import (Chunk, FakeReader, TfidfRetriever, chunk_by_paragraph,  # noqa: E402
                          content_words, load_handbook, split_sentences)

DATA = Path(__file__).resolve().parent.parent / "data"
ABSTAIN = "I could not find this in the help center."
PRODUCT_WORDS = {"quillpad"}          # appears in half the corpus, so it says nothing about relevance


# ----------------------------------------------------------------- data

def load_corpus(path: Path = DATA / "handbook.md") -> list[Chunk]:
    """Paragraph chunks of every document in the help center."""
    return [c for doc in load_handbook(path) for c in chunk_by_paragraph(doc)]


def load_evalset(path: Path = DATA / "evalset.json", split: str | None = None) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    return [it for it in items if split in (None, it["split"])]


def topical_words(text: str) -> set[str]:
    return content_words(text) - PRODUCT_WORDS


# ----------------------------------------------------------------- tools

def make_search_tool(retriever: TfidfRetriever, k: int = 3) -> AgentTool:
    """search_docs(query): the top-k paragraphs as lines '[doc_id] text'."""
    def search_docs(query: str) -> str:
        hits = retriever.retrieve(query, k)
        return "\n".join(f"[{c.doc_id}] {c.text}" for c, _ in hits)
    return AgentTool("search_docs", "Search the help center; returns the best matching paragraphs, each "
                     "prefixed by its document id in brackets.", {"query": "string"}, search_docs)


def make_tools(retriever: TfidfRetriever, k: int = 3) -> list[AgentTool]:
    return [make_search_tool(retriever, k),
            AgentTool("calculate", "Evaluate an arithmetic expression.", {"expression": "string"}, calculate)]


# ----------------------------------------------------------------- the stand-in model

CALC_MONTH = re.compile(r"(\d+) seats? on the (Plus|Team) plan cost per month")
CALC_YEAR = re.compile(r"(\d+) seats? on the (Plus|Team) plan cost for a year with annual billing")
CALC_STUDENT = re.compile(r"one (Plus) seat cost per month for a verified student")
CALC_STORAGE = re.compile(r"total storage do (\d+) (Plus|Team) seats get")
OBS_LINE = re.compile(r"^\[(\w+)\] (.*)$", re.M)


def _act(thought: str, action: str, args: dict) -> str:
    return f"Thought: {thought}\nAction: {action}\nAction Input: {json.dumps(args)}"


@dataclass
class FakeRagAgentModel:
    """Deterministic stand-in for an LLM that answers help-center questions.

    Fact questions: search once with the question, answer with the best-matching
    sentence (at least `min_overlap` shared topical words), or abstain.
    Calculation questions: search for each missing number (price, discount,
    storage per seat), then call `calculate`, then answer with the result.
    """

    min_overlap: int = 2
    calls: int = 0

    def __call__(self, messages: list[dict]) -> str:
        self.calls += 1
        question = messages[1]["content"]
        searches, observations, computed = [], [], None
        for i in range(2, len(messages) - 1):
            if messages[i]["role"] != "assistant" or not messages[i + 1]["content"].startswith("Observation: "):
                continue
            step = parse_reply(messages[i]["content"])
            obs = messages[i + 1]["content"].removeprefix("Observation: ")
            if step.action == "search_docs":
                searches.append(step.action_input["query"])
                observations.append(obs)
            elif step.action == "calculate" and not obs.startswith("Error"):
                computed = float(obs)
        lines = [(d, t) for obs in observations for d, t in OBS_LINE.findall(obs)]
        text = " ".join(t for _, t in lines)

        def source(pattern: str) -> tuple[float, str] | None:
            for doc, line in lines:
                m = re.search(pattern, line)
                if m:
                    return float(m.group(1)), doc
            return None

        for pattern, kind in ((CALC_YEAR, "year"), (CALC_MONTH, "month"), (CALC_STUDENT, "student"),
                              (CALC_STORAGE, "storage")):
            m = pattern.search(question)
            if m:
                return self._calculate(kind, m, searches, source, computed, lines)
        return self._fact(question, searches, lines, text)

    def _fact(self, question: str, searches: list[str], lines: list[tuple[str, str]], text: str) -> str:
        if not searches:
            return _act("I will search the help center with the question.", "search_docs", {"query": question})
        q_words = topical_words(question)
        best, best_score = None, 0
        for doc, line in lines:
            for sent in split_sentences(line):
                score = len(q_words & topical_words(sent))
                if score > best_score:
                    best, best_score = (doc, sent), score
        if best is not None and best_score >= self.min_overlap:
            return f"Thought: The best sentence answers it.\nFinal Answer: {best[1]} [{best[0]}]"
        return f"Thought: The search results do not answer this.\nFinal Answer: {ABSTAIN}"

    def _calculate(self, kind, m, searches, source, computed, lines) -> str:
        plan = m.group(2) if kind != "student" else "Plus"
        needs = {"price": (rf"The {plan} plan costs \$(\d+(?:\.\d+)?) per seat per month",
                           [f"{plan} plan price per seat per month"])}
        if kind == "year":
            needs["discount"] = (r"Annual billing takes (\d+)% off", ["annual billing discount"])
        if kind == "student":
            needs["discount"] = (r"Verified students get (\d+)% off the Plus plan",
                                 ["student discount Plus plan", "education discount for verified students"])
        if kind == "storage":
            needs = {"storage": (rf"The {plan} plan includes (\d+) GB per seat", [f"{plan} plan storage per seat"])}
        found = {name: source(pattern) for name, (pattern, _) in needs.items()}
        for name, (_, queries) in needs.items():
            if found[name] is None:
                untried = [q for q in queries if q not in searches]
                if not untried:
                    return f"Thought: The searches did not give the {name}.\nFinal Answer: {ABSTAIN}"
                why = f"I still need the {name}." if not searches or untried == queries else \
                    f"That search missed the {name}; I will rephrase."
                return _act(why, "search_docs", {"query": untried[0]})
        cites = "".join(f" [{d}]" for d in dict.fromkeys(doc for _, doc in found.values()))
        n = int(m.group(1)) if kind != "student" else 1
        if kind == "month":
            expr, fmt = f"{n} * {found['price'][0]:g}", "${:,.2f}"
        elif kind == "year":
            expr, fmt = f"{n} * {found['price'][0]:g} * 12 * (1 - {found['discount'][0]:g} / 100)", "${:,.2f}"
        elif kind == "student":
            expr, fmt = f"{found['price'][0]:g} * (1 - {found['discount'][0]:g} / 100)", "${:,.2f}"
        else:
            expr, fmt = f"{n} * {found['storage'][0]:g}", "{:,.0f} GB"
        if computed is None:
            return _act("I have every number; now I compute.", "calculate", {"expression": expr})
        return f"Thought: I have the result.\nFinal Answer: {fmt.format(computed)}.{cites}"


# ----------------------------------------------------------------- scoring

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def abstained(answer: str | None) -> bool:
    return answer is None or "could not find" in answer.lower() or answer.lower().startswith("i don't know")


def answer_correct(item: dict, answer: str | None) -> bool:
    """fact: the gold phrase is in the answer. calc: some number in the answer equals the gold value
    to the cent. unanswerable: the system abstained."""
    if item["kind"] == "unanswerable":
        return abstained(answer)
    if answer is None or abstained(answer):
        return False
    if item["kind"] == "fact":
        return normalize(item["answer"]) in normalize(answer)
    return any(abs(float(n.replace(",", "").rstrip(".")) - item["value"]) < 0.005 for n in NUMBER.findall(answer))


def cited_docs(answer: str | None) -> list[str]:
    return re.findall(r"\[([a-z]+)\]", answer or "")


# ----------------------------------------------------------------- the two systems

def retrieved_docs_from_trace(result: AgentResult) -> list[str]:
    """Document ids that appeared in search observations, in order of first appearance."""
    docs: list[str] = []
    for s in result.trace:
        if s.get("tool") == "search_docs":
            for doc, _ in OBS_LINE.findall(s.get("observation", "")):
                if doc not in docs:
                    docs.append(doc)
    return docs


def run_agent_system(item: dict, retriever: TfidfRetriever, k: int = 3,
                     model_factory: Callable[[], FakeRagAgentModel] = FakeRagAgentModel,
                     max_steps: int = 6) -> dict:
    """Answer one eval item with the agent and return a row of measurements."""
    result = run_agent(model_factory(), item["q"], make_tools(retriever, k), max_steps=max_steps,
                       max_observation_chars=1200)
    docs = retrieved_docs_from_trace(result)
    return _row(item, result.answer, docs, result)


def run_one_shot_system(item: dict, retriever: TfidfRetriever, k: int = 3) -> dict:
    """The 13.4 baseline: one retrieval with the question, one read."""
    hits = retriever.retrieve(item["q"], k)
    sources = "\n".join(f"[{i}] ({c.title}) {c.text}" for i, (c, _) in enumerate(hits, 1))
    messages = [{"role": "system", "content": "Answer from the numbered sources and cite them."},
                {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {item['q']}"}]
    answer = FakeReader()(messages)
    return _row(item, answer, list(dict.fromkeys(c.doc_id for c, _ in hits)), None)


def _row(item: dict, answer: str | None, docs: list[str], result: AgentResult | None) -> dict:
    gold = set(item["docs"])
    row = {"id": item["id"], "kind": item["kind"], "split": item["split"], "answer": answer, "docs": docs,
           "correct": answer_correct(item, answer),
           "recall": len(gold & set(docs)) / len(gold) if gold else None,
           "steps": 0, "searches": 0, "tokens": 0, "stop_reason": "one_shot", "trace": None}
    if result is not None:
        row.update(steps=len(result.trace), tokens=result.input_tokens + result.output_tokens,
                   searches=sum(s.get("tool") == "search_docs" for s in result.trace),
                   stop_reason=result.stop_reason, trace=to_eval_trace(result, row["correct"]))
    return row


# ----------------------------------------------------------------- the eval suite

def summarize(rows: list[dict]) -> dict:
    """Headline numbers with 95% bootstrap intervals (13.13) over the given rows."""
    correct = np.array([r["correct"] for r in rows], dtype=float)
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    unans = [r for r in rows if r["kind"] == "unanswerable"]
    recall = np.array([r["recall"] for r in answerable], dtype=float)
    out = {"n": len(rows), "accuracy": bootstrap_ci(correct),
           "retrieval_recall": bootstrap_ci(recall) if len(recall) else None,
           "answerable_accuracy": float(np.mean([r["correct"] for r in answerable])) if answerable else None,
           "abstain_rate": float(np.mean([r["correct"] for r in unans])) if unans else None,
           "mean_tokens": float(np.mean([r["tokens"] for r in rows]))}
    traces = [r["trace"] for r in rows if r["trace"] is not None]
    if traces:
        out["trajectory"] = trajectory_metrics(traces, {"search_docs", "calculate"})
    return out


def by_kind(rows: list[dict]) -> dict[str, float]:
    return {k: float(np.mean([r["correct"] for r in rows if r["kind"] == k]))
            for k in ("fact", "calc", "unanswerable") if any(r["kind"] == k for r in rows)}


def cited_ok(row: dict) -> bool:
    """Every cited document id was actually retrieved (no invented citations)."""
    return set(cited_docs(row["answer"])) <= set(row["docs"])


def compare(new_rows: list[dict], old_rows: list[dict]):
    """Regression gate (13.13) over paired rows: blocks when the new system is credibly worse."""
    new = np.array([r["correct"] for r in new_rows], dtype=float)
    old = np.array([r["correct"] for r in old_rows], dtype=float)
    return regression_gate(new, old, [r["id"] for r in new_rows], tolerance=0.0, max_regressions=1)


def single_query_recall(retriever: TfidfRetriever, items: list[dict], k: int) -> dict[str, float]:
    """Document-level recall@k when the question itself is the only query, per question kind.

    recall@k = |gold documents found in the top-k chunks| / |gold documents|, averaged over
    the answerable items of that kind (unanswerable items have no gold document)."""
    out = {}
    for kind in ("fact", "calc"):
        vals = []
        for it in items:
            if it["kind"] != kind:
                continue
            found = {c.doc_id for c, _ in retriever.retrieve(it["q"], k)}
            vals.append(len(found & set(it["docs"])) / len(it["docs"]))
        out[kind] = float(np.mean(vals))
    return out


def short_trace(result: AgentResult, width: int = 70) -> str:
    """One line per step: tool call and the start of what came back."""
    lines = []
    for s in result.trace:
        if s["kind"] == "tool":
            obs = s["observation"].replace("\n", " | ")
            lines.append(f'{s["step"]} {s["tool"]}({json.dumps(s["args"])}) -> {obs[:width]}...')
        else:
            lines.append(f'{s["step"]} FINAL {s["answer"]}')
    return "\n".join(lines)
