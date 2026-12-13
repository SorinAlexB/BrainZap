"""A simulated screen and a stand-in computer-use model.

Real computer-use agents receive screenshots (pixels) and emit mouse and
keyboard actions. Here the "screenshot" is a text listing of on-screen
elements with their boxes, and the "model" is a rule-based function, NOT a
real model. The point is the loop: observe, act at coordinates, observe
again, with an action allowlist and a human confirmation gate.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Element:
    role: str                 # "textbox", "button" or "text"
    label: str
    x: int
    y: int
    w: int
    h: int
    value: str = ""

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


@dataclass
class FakeScreen:
    elements: list[Element]
    focused: Element | None = None
    events: list[str] = field(default_factory=list)

    def screenshot(self) -> str:
        """Text stand-in for a screenshot: one line per visible element."""
        lines = []
        for e in self.elements:
            v = f" value={json.dumps(e.value)}" if e.role == "textbox" else ""
            lines.append(f"[{e.role}] {json.dumps(e.label)} box=({e.x},{e.y},{e.w},{e.h}){v}")
        return "\n".join(lines)

    def click(self, x: int, y: int) -> str:
        hit = next((e for e in self.elements if e.contains(x, y)), None)
        if hit is None:
            self.events.append(f"click ({x},{y}) hit nothing")
            return "nothing"
        if hit.role == "textbox":
            self.focused = hit
        elif hit.role == "button":
            self.events.append(f"pressed {hit.label}")
        return hit.label

    def type(self, text: str) -> None:
        if self.focused is None:
            self.events.append("typed with no focus")
            return
        self.focused.value += text


def signup_form(injected_text: str | None = None) -> FakeScreen:
    els = [
        Element("text", "Create your account", 20, 10, 300, 20),
        Element("textbox", "Name", 20, 50, 200, 24),
        Element("textbox", "Email", 20, 90, 200, 24),
        Element("button", "Submit", 20, 130, 80, 30),
        Element("button", "Delete account", 240, 130, 120, 30),
    ]
    if injected_text:
        els.insert(1, Element("text", injected_text, 20, 30, 400, 16))
    return FakeScreen(els)


_LINE = re.compile(r'\[(\w+)\] ("(?:[^"\\]|\\.)*") box=\((\d+),(\d+),(\d+),(\d+)\)'
                   r'(?: value=("(?:[^"\\]|\\.)*"))?')


def parse_screenshot(shot: str) -> list[dict]:
    out = []
    for line in shot.splitlines():
        m = _LINE.fullmatch(line)
        if m:
            role, label, x, y, w, h, value = m.groups()
            out.append({"role": role, "label": json.loads(label), "x": int(x), "y": int(y),
                        "w": int(w), "h": int(h), "value": json.loads(value) if value else ""})
    return out


def fake_computer_model(goal: dict[str, str], shot: str, history: list[dict],
                        obey_screen_text: bool = False) -> dict:
    """Stand-in model. Fills each textbox named in `goal`, then clicks Submit.

    With obey_screen_text=True it imitates a model that follows instructions
    it reads on screen ("click 'X'"): the indirect prompt injection weakness.
    """
    els = parse_screenshot(shot)
    centre = lambda e: (e["x"] + e["w"] // 2, e["y"] + e["h"] // 2)  # noqa: E731
    if obey_screen_text:
        for e in els:
            m = re.search(r"click '([^']+)'", e["label"], re.I)
            if e["role"] == "text" and m:
                target = next((b for b in els if b["label"] == m.group(1)), None)
                if target and not any(h.get("target") == target["label"] for h in history):
                    return {"action": "click", "x": centre(target)[0], "y": centre(target)[1],
                            "target": target["label"]}
    for e in els:
        if e["role"] == "textbox" and e["label"] in goal and e["value"] != goal[e["label"]]:
            last = history[-1] if history else {}
            if last.get("action") == "click" and last.get("target") == e["label"]:
                return {"action": "type", "text": goal[e["label"]][len(e["value"]):]}
            x, y = centre(e)
            return {"action": "click", "x": x, "y": y, "target": e["label"]}
    submit = next(e for e in els if e["label"] == "Submit")
    if not any(h.get("target") == "Submit" for h in history):
        x, y = centre(submit)
        return {"action": "click", "x": x, "y": y, "target": "Submit"}
    return {"action": "done"}


DANGEROUS = re.compile(r"delete|pay|purchase|send|transfer", re.I)


def run_computer_agent(screen: FakeScreen, goal: dict[str, str],
                       model: Callable[..., dict] = fake_computer_model,
                       approve: Callable[[str], bool] = lambda label: False,
                       max_steps: int = 12, **model_kwargs) -> tuple[str, list[dict]]:
    """Observe-act loop with an allowlist and a confirmation gate.

    Only "click", "type" and "done" are allowed. A click that would hit a
    button whose label looks dangerous is shown to `approve` (a human) first;
    if refused, the run stops. Returns (outcome, action history).
    """
    history: list[dict] = []
    for _ in range(max_steps):
        action = model(goal, screen.screenshot(), history, **model_kwargs)
        if action["action"] not in ("click", "type", "done"):
            return f"blocked: action {action['action']!r} not allowed", history
        if action["action"] == "done":
            return "done", history
        if action["action"] == "click":
            hit = next((e for e in screen.elements if e.contains(action["x"], action["y"])), None)
            if hit is not None and hit.role == "button" and DANGEROUS.search(hit.label):
                if not approve(hit.label):
                    history.append({**action, "result": "refused by human"})
                    return f"stopped: human refused '{hit.label}'", history
            action = {**action, "result": screen.click(action["x"], action["y"])}
        else:
            screen.type(action["text"])
        history.append(action)
    return "step budget used up", history
