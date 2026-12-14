"""A toy container image builder, a Dockerfile linter and a dependency scanner.

Chapter 14.12. Nothing here talks to Docker. It models the three ideas that explain
how images behave: layers are content-addressed and cached, deleting a file in a
later layer does not make the image smaller, and the build recipe and the packages
inside can be checked before anything is shipped. The advisory data are INVENTED.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Layers, caching, digests and tags
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Step:
    """One build instruction. `adds` maps path -> content for the files the step writes.

    A COPY step's identity includes the bytes it copies; a RUN step's identity is only its
    command text (the builder cannot know what the command would produce without running it).
    """
    kind: str                                   # FROM, COPY or RUN
    text: str
    adds: tuple[tuple[str, str], ...] = ()      # (path, content): decides the layer's identity
    sizes: tuple[tuple[str, int], ...] = ()     # (path, size in MB): decides the layer's size
    deletes: tuple[str, ...] = ()


def copy_step(text: str, files: dict[str, tuple[str, int]]) -> Step:
    """`files` maps a path to (content, size in MB). The content is hashed; the size is accounted."""
    return Step("COPY", text, adds=tuple(sorted((p, c) for p, (c, _) in files.items())),
                sizes=tuple(sorted((p, mb) for p, (_, mb) in files.items())))


def run_step(text: str, writes: dict[str, int] | None = None, deletes: tuple[str, ...] = ()) -> Step:
    return Step("RUN", text, sizes=tuple(sorted((writes or {}).items())), deletes=deletes)


@dataclass(frozen=True)
class Layer:
    id: str
    step: Step
    size_mb: int
    cached: bool


@dataclass
class Image:
    layers: list[Layer]

    @property
    def digest(self) -> str:
        """The image digest: a hash over the ordered layer ids, so any change anywhere changes it."""
        return "sha256:" + sha("".join(layer.id for layer in self.layers))

    @property
    def size_mb(self) -> int:
        """What is stored and shipped: the sum of all layers, deleted files included."""
        return sum(layer.size_mb for layer in self.layers)

    def files(self) -> dict[str, int]:
        """The final file system: later layers overwrite or delete (a whiteout) earlier files."""
        fs: dict[str, int] = {}
        for layer in self.layers:
            fs.update(dict(layer.step.sizes))
            for path in layer.step.deletes:
                fs.pop(path, None)
        return fs

    @property
    def visible_size_mb(self) -> int:
        return sum(self.files().values())


def build(steps: list[Step], cache: set[str]) -> Image:
    """Build an image, reusing any layer whose id is already in `cache`.

    A layer's id hashes its parent's id and the step's identity. Once one layer misses the cache,
    every later layer has a new parent id and misses too.
    """
    layers: list[Layer] = []
    parent = ""
    for step in steps:
        identity = step.kind + "|" + step.text
        if step.kind == "COPY":
            identity += "|" + "|".join(f"{p}={sha(c)}" for p, c in step.adds)
        lid = sha(parent + "|" + identity)[:12]
        size = sum(s for _, s in step.sizes)
        layers.append(Layer(lid, step, size, lid in cache))
        cache.add(lid)
        parent = lid
    return Image(layers)


class Registry:
    """Tags are movable labels; a digest names exactly one image forever."""

    def __init__(self) -> None:
        self.images: dict[str, Image] = {}
        self.tags: dict[str, str] = {}

    def push(self, name: str, tag: str, image: Image) -> str:
        self.images[image.digest] = image
        self.tags[f"{name}:{tag}"] = image.digest
        return image.digest

    def resolve(self, reference: str) -> Image:
        """`name:tag` follows the tag as it is now; `name@sha256:...` is pinned."""
        if "@" in reference:
            return self.images[reference.split("@", 1)[1]]
        return self.images[self.tags[reference]]


# ---------------------------------------------------------------------------
# A Dockerfile linter
# ---------------------------------------------------------------------------


def parse_dockerfile(text: str) -> list[tuple[int, str, str]]:
    """(line number, INSTRUCTION, arguments) with continuation lines joined and comments dropped."""
    out: list[tuple[int, str, str]] = []
    pending = ""
    start = 0
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not pending and (not line or line.startswith("#")):
            continue
        if not pending:
            start = number
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        full = (pending + line).strip()
        pending = ""
        word, _, rest = full.partition(" ")
        out.append((start, word.upper(), rest.strip()))
    return out


SECRET_NAME = re.compile(r"(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY)", re.I)


def lint_dockerfile(text: str) -> list[tuple[int, str, str]]:
    """Return (line, rule, message) for common mistakes. Rule ids are this chapter's own, not Hadolint's."""
    items = parse_dockerfile(text)
    found: list[tuple[int, str, str]] = []
    installed_deps_at = None
    for line, ins, args in items:
        if ins == "FROM":
            image = args.split()[0]
            if "@sha256:" not in image and (":" not in image or image.endswith(":latest")):
                found.append((line, "D1", f"base image '{image}' is not pinned to a version or digest"))
        if ins == "ADD":
            found.append((line, "D2", "ADD also unpacks archives and fetches URLs; use COPY unless you need that"))
        if ins in ("ENV", "ARG") and SECRET_NAME.search(args.split("=")[0].split()[0]):
            found.append((line, "D3", "a secret-looking name in ENV or ARG is stored in the image layers"))
        if ins == "RUN":
            if "pip install" in args:
                if "--no-cache-dir" not in args:
                    found.append((line, "D4", "pip install without --no-cache-dir keeps the download cache in the layer"))
                if "requirements" in args and installed_deps_at is None:
                    installed_deps_at = line
            if "apt-get install" in args and "rm -rf /var/lib/apt/lists" not in args:
                found.append((line, "D5", "apt-get install without removing /var/lib/apt/lists in the same RUN"))
    copied_all_before = [ln for ln, ins, a in items if ins == "COPY" and a.split()[:1] == ["."]]
    if installed_deps_at is not None and copied_all_before and copied_all_before[0] < installed_deps_at:
        found.append((copied_all_before[0], "D6", "COPY . before installing dependencies: any code edit re-runs the install"))
    if not any(ins == "USER" for _, ins, _ in items):
        found.append((items[-1][0] if items else 1, "D7", "no USER instruction: the process runs as root"))
    return sorted(found)


# ---------------------------------------------------------------------------
# A dependency scanner with a severity gate (invented advisories)
# ---------------------------------------------------------------------------

SEVERITY = {"low": 1, "medium": 2, "high": 3, "critical": 4}

# INVENTED data: (package, fixed in version, id, severity). Real scanners read a vulnerability
# database such as the Open Source Vulnerabilities (OSV) feed; these entries are not real.
TOY_ADVISORIES = [
    ("fastlib", (2, 4, 0), "TOY-0001", "critical"),
    ("fastlib", (2, 1, 0), "TOY-0002", "medium"),
    ("imgkit", (1, 9, 5), "TOY-0003", "high"),
    ("yamlish", (6, 0, 0), "TOY-0004", "low"),
]


def parse_requirements(text: str) -> dict[str, tuple[int, ...]]:
    """Parse lines like `name==1.2.3` (comments and blanks ignored) into {name: version tuple}."""
    out: dict[str, tuple[int, ...]] = {}
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        name, sep, version = line.partition("==")
        if not sep:
            raise ValueError(f"not pinned with '==': {line!r}")
        out[name.strip().lower()] = tuple(int(p) for p in version.strip().split("."))
    return out


def scan(requirements: dict[str, tuple[int, ...]], advisories=TOY_ADVISORIES) -> list[dict]:
    """A package is affected by an advisory when its version is below the fixed version."""
    found = []
    for name, fixed, adv_id, severity in advisories:
        version = requirements.get(name)
        if version is not None and version < fixed:
            found.append({"package": name, "installed": ".".join(map(str, version)),
                          "fixed_in": ".".join(map(str, fixed)), "id": adv_id, "severity": severity})
    return sorted(found, key=lambda f: (-SEVERITY[f["severity"]], f["package"]))


def gate(findings: list[dict], fail_on: str = "high") -> bool:
    """True when the build may proceed: no finding at or above `fail_on`."""
    if fail_on not in SEVERITY:
        raise ValueError(f"unknown severity {fail_on!r}")
    return all(SEVERITY[f["severity"]] < SEVERITY[fail_on] for f in findings)
