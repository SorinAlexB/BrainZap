"""Plan an ML project week by week: split big tasks, respect dependencies, pack weeks (chapter 17.5, Step 9)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    hours: float
    deps: tuple[str, ...] = ()


@dataclass
class Week:
    number: int
    tasks: list[str]
    hours: float
    demo: str                 # the last task finished that week: what you can show


def split_task(task: Task, max_hours: float = 4.0) -> list[Task]:
    """Cut a task into equal parts of at most `max_hours`, named 'name (1/3)'.

    Part i depends on part i-1, and the first part keeps the original dependencies; a task
    that needs to be split is referred to by the name of its last part.
    """
    if task.hours <= max_hours:
        return [task]
    n = math.ceil(task.hours / max_hours)
    parts = []
    for i in range(1, n + 1):
        name = f"{task.name} ({i}/{n})"
        parts.append(Task(name, task.hours / n, task.deps if i == 1 else (parts[-1].name,)))
    return parts


def plan_weeks(tasks: list[Task], hours_per_week: float, max_task_hours: float = 4.0) -> list[Week]:
    """Split long tasks, order them so dependencies come first, and pack them into weeks (first fit).

    A task goes into the earliest week that is not before any of its dependencies' weeks and still
    has room. Ties in the order follow the input order. Raises ValueError on unknown dependencies,
    cycles, or a week shorter than the largest task.
    """
    if hours_per_week < max_task_hours:
        raise ValueError("hours_per_week must be at least max_task_hours")
    last_part: dict[str, str] = {}
    split: list[Task] = []
    names = {t.name for t in tasks}
    for t in tasks:
        parts = split_task(t, max_task_hours)
        last_part[t.name] = parts[-1].name
        split.extend(parts)
    fixed = []
    for t in split:
        deps = []
        for d in t.deps:
            if d in last_part:
                deps.append(last_part[d])
            elif any(s.name == d for s in split):
                deps.append(d)                          # a part of the same split task
            else:
                raise ValueError(f"{t.name}: unknown dependency {d!r}")
        fixed.append(Task(t.name, t.hours, tuple(deps)))
    if len(names) != len(tasks):
        raise ValueError("duplicate task names")
    # Kahn's algorithm, always taking the earliest remaining task that is ready
    done: list[Task] = []
    left = list(fixed)
    placed = set()
    while left:
        ready = next((t for t in left if all(d in placed for d in t.deps)), None)
        if ready is None:
            raise ValueError("dependency cycle among: " + ", ".join(t.name for t in left))
        done.append(ready)
        placed.add(ready.name)
        left.remove(ready)
    week_of: dict[str, int] = {}
    weeks: list[Week] = []
    for t in done:
        w = max((week_of[d] for d in t.deps), default=0)
        while True:
            while len(weeks) <= w:
                weeks.append(Week(len(weeks) + 1, [], 0.0, ""))
            if weeks[w].hours + t.hours <= hours_per_week + 1e-9:
                break
            w += 1
        weeks[w].tasks.append(t.name)
        weeks[w].hours += t.hours
        weeks[w].demo = t.name
        week_of[t.name] = w
    return weeks
