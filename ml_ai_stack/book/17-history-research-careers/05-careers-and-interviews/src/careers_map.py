"""Map typical ML-related roles to the parts and chapters of this book, plan study
from what you have finished, and check a portfolio project against a checklist.

The role descriptions are this book's own simplification of common job families.
Titles and responsibilities differ between organisations; read real job
descriptions and use this as a starting map, not a definition."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROADMAP = Path(__file__).resolve().parents[4] / "tools" / "roadmap.yaml"


def load_chapters(path: Path = ROADMAP) -> dict[str, list[str]]:
    """{part id: [chapter folder names]} from the roadmap, in order."""
    data = yaml.safe_load(path.read_text())
    return {p["id"]: [c[0] for c in p.get("chapters", [])] for p in data["parts"]}


@dataclass(frozen=True)
class Role:
    name: str
    work: str                               # what the job is about, in one sentence
    core: tuple[str, ...]                   # part ids you need to be solid in
    chapters: tuple[tuple[str, str], ...]   # (part id, chapter folder) that this role leans on especially
    evidence: str                           # what a portfolio should show for this role


ROLES: dict[str, Role] = {r.name: r for r in [
    Role("data analyst",
         "answer business questions with queries, summaries, charts and simple models",
         ("01-cs-foundations", "03-probability-and-statistics", "05-data-science"),
         (("01-cs-foundations", "08-sql-and-databases"), ("03-probability-and-statistics", "11-hypothesis-testing")),
         "a well-argued analysis with clean data handling, correct statistics and clear charts"),
    Role("data scientist",
         "frame a problem, build and evaluate models on tabular data, and communicate results and uncertainty",
         ("03-probability-and-statistics", "05-data-science", "06-classical-ml"),
         (("06-classical-ml", "06-evaluation-metrics"), ("06-classical-ml", "07-cross-validation-and-tuning"),
          ("06-classical-ml", "21-capstone-tabular-project")),
         "an end-to-end project with a baseline, a justified metric, error analysis and stated limits"),
    Role("machine learning engineer",
         "turn models into reliable software: training pipelines, serving, monitoring",
         ("01-cs-foundations", "06-classical-ml", "08-deep-learning-core", "14-ml-production"),
         (("01-cs-foundations", "10-software-engineering-for-ml"), ("14-ml-production", "09-mlops-pipelines-and-ci-cd"),
          ("14-ml-production", "08-monitoring-and-drift")),
         "a deployed model with tests, a pipeline, monitoring and a rollback story"),
    Role("research scientist or engineer",
         "invent or extend methods and test them with careful experiments",
         ("02-math-foundations", "03-probability-and-statistics", "07-statistical-learning-theory", "08-deep-learning-core", "09-architectures"),
         (("17-history-research-careers", "02-reading-papers"), ("17-history-research-careers", "03-reproducing-a-paper"),
          ("09-architectures", "05-transformer-from-scratch")),
         "reproductions and small original experiments, with variance, ablations and honest negative results"),
    Role("LLM application engineer",
         "build products around language models: retrieval, tools, evaluation, cost control",
         ("12-llms", "13-llm-and-agent-engineering", "14-ml-production"),
         (("13-llm-and-agent-engineering", "05-advanced-rag"), ("13-llm-and-agent-engineering", "15-capstone-rag-agent"),
          ("12-llms", "19-evaluating-llms")),
         "an LLM application with an evaluation suite, cost accounting and failure analysis"),
    Role("ML platform or MLOps engineer",
         "build the systems that other people train and serve models on",
         ("01-cs-foundations", "14-ml-production", "15-system-design"),
         (("15-system-design", "11-system-design-method"), ("14-ml-production", "03-experiment-tracking")),
         "infrastructure code with documented design decisions, tests, and measured performance"),
]}


def validate_roles(chapters: dict[str, list[str]]) -> list[str]:
    """Names in ROLES that do not exist in the roadmap (should be empty)."""
    problems = []
    for r in ROLES.values():
        for part in r.core:
            if part not in chapters:
                problems.append(f"{r.name}: unknown part {part}")
        for part, ch in r.chapters:
            if part not in chapters or ch not in chapters[part]:
                problems.append(f"{r.name}: unknown chapter {part}/{ch}")
    return problems


def study_plan(role: str, completed_parts: set[str], chapters: dict[str, list[str]]) -> list[str]:
    """Parts of the role's core not yet completed, in book order, followed by the
    role's key chapters that fall in parts you have completed (to review)."""
    r = ROLES[role]
    order = list(chapters)
    todo = sorted((p for p in r.core if p not in completed_parts), key=order.index)
    review = [f"{p}/{c}" for p, c in r.chapters if p in completed_parts]
    return todo + review


# --- portfolio checklist -------------------------------------------------------------

PORTFOLIO_ITEMS = {
    "problem_statement": "README opens with the problem and the result, not the tools",
    "data_provenance": "data source, licence and any personal data handling are stated",
    "baseline": "a simple baseline is reported next to the main model",
    "metric_justified": "the metric is chosen for the problem and the choice is explained",
    "validation_sound": "validation avoids leakage (time or group splits where needed)",
    "variance_reported": "results come with seeds or intervals, not one number",
    "error_analysis": "failures are examined and shown, not only the average score",
    "reproducible": "one command or notebook reproduces the numbers; seeds and versions are fixed",
    "tests": "key functions have tests",
    "limitations": "limitations and what you would do next are stated honestly",
    "no_secrets": "no credentials, no private data in the repository or history",
}


@dataclass
class PortfolioProject:
    name: str
    items: set[str] = field(default_factory=set)       # keys of PORTFOLIO_ITEMS that are satisfied


def portfolio_gaps(project: PortfolioProject) -> list[str]:
    """Checklist items not yet satisfied, in checklist order."""
    unknown = project.items - set(PORTFOLIO_ITEMS)
    if unknown:
        raise ValueError(f"unknown checklist items: {sorted(unknown)}")
    return [k for k in PORTFOLIO_ITEMS if k not in project.items]
