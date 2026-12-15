# 1.4 Scripting and automation: Bash and Python

> Track: **Core** · Time: ~20 min · Prerequisites: [1.2 Linux for backend engineers and operators](../02-linux-for-backend-engineers/README.md)
>
> You will be able to: write Bash scripts that fail loudly instead of silently, process text and JSON on the command line, know when to switch from Bash to Python or Go, and make scripts safe to run twice.

## Why this matters

Every team has a folder of scripts that deploy, rotate, back up and clean up. Most incidents caused by them share a shape: a command failed, the script carried on, and the next line deleted the wrong thing (`rm -rf "$DIR/"` with `DIR` empty). Or the script worked once and broke when run again halfway through. Operators and DevOps engineers live in scripts; a few habits make them safe.

## The essentials

### Bash that fails loudly

Start every script with:

```bash
#!/usr/bin/env bash
set -euo pipefail          # exit on error, on unset variables, and on failure inside a pipe
IFS=$'\n\t'                # split only on newlines and tabs, not spaces
```

Then: quote every expansion (`"$file"`, `"${array[@]}"`), use `[[ ]]` for tests, `$(...)` for command substitution, and `local` variables inside functions. Run [ShellCheck](https://www.shellcheck.net/) on every script, in CI too: it catches most quoting and word-splitting bugs before they run.

`set -e` has traps: it does not fire inside `if` conditions, in commands joined with `||` or `&&`, or in many subshell contexts. Check critical commands explicitly and print a clear message.

### Clean up and report

```bash
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT                       # always clean up, even on failure
trap 'echo "failed at line $LINENO" >&2' ERR    # say where it broke
```

### Text and JSON on the command line

| Tool | Use it for |
| --- | --- |
| `grep -E`, `rg` | Find lines matching a pattern |
| `sed` | Replace text in a stream (`sed -E 's/old/new/g'`) |
| `awk` | Columns and simple sums (`awk '{s+=$3} END {print s}'`) |
| `sort`, `uniq -c`, `head`, `cut` | Counting and ranking |
| `jq` | Query and reshape JSON (`jq -r '.items[].name'`) |
| `xargs -P` | Run a command for each input, in parallel |

A one-liner that ranks the top client IPs in an access log is the classic example: `awk '{print $1}' access.log | sort | uniq -c | sort -rn | head`.

### When to switch to Python or Go

```mermaid
flowchart TD
  T[New automation task]:::note --> Q1{"Mostly calling commands<br/>and moving files?"}:::service
  Q1 -->|"yes, under ~100 lines"| B[Bash with set -euo pipefail and ShellCheck]:::service
  Q1 -->|"no"| Q2{"Needs data structures,<br/>APIs, retries or tests?"}:::service
  Q2 -->|"yes"| P[Python with argparse, logging and pytest]:::infra
  Q2 -->|"needs one static binary<br/>or high concurrency"| G[Go CLI]:::infra
  B -.->|"grows past 100 lines<br/>or gains logic"| P
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Bash is right for gluing commands together; once a script needs data structures, API calls or tests, rewrite it before it grows further.*

Python is the default for operations tooling: readable, a large standard library (`subprocess`, `pathlib`, `json`, `argparse`, `logging`), and SDKs for every cloud. Go is the choice for tools you ship to many machines, because it compiles to one static binary. Both can be tested; Bash mostly cannot.

### Idempotent and safe

Automation runs again: after a failure, from a cron job, by a colleague. Make each step **idempotent**: check before you create (`mkdir -p`, "create if not exists"), and converge to a desired state rather than applying a change. Add a `--dry-run` flag that prints what would change. Never pass secrets as command-line arguments (they show up in `ps` and shell history); read them from the environment or a file.

## In practice

A small, testable Python CLI that deletes old backups, with a dry run:

```python
#!/usr/bin/env python3
"""Delete backup files older than N days. Safe to run repeatedly."""
import argparse, logging, time
from pathlib import Path

def old_files(folder: Path, days: int, now: float) -> list[Path]:
    cutoff = now - days * 86_400
    return sorted(p for p in folder.glob("*.dump") if p.stat().st_mtime < cutoff)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for p in old_files(args.folder, args.days, time.time()):
        logging.info("%s %s", "would delete" if args.dry_run else "deleting", p)
        if not args.dry_run:
            p.unlink(missing_ok=True)      # idempotent: a second run is a no-op
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

`old_files` takes `now` as an argument, so a test can check it without waiting fourteen days.

## Production checklist

- [ ] Every Bash script starts with `set -euo pipefail` and passes ShellCheck in CI.
- [ ] Every expansion is quoted; no `rm -rf` on a path that could be empty.
- [ ] Scripts clean up with `trap ... EXIT` and report failures with the line number.
- [ ] Destructive scripts have `--dry-run` and are safe to run twice.
- [ ] Secrets come from the environment or a secrets manager, never from arguments.
- [ ] Scripts with logic are in Python or Go, with tests, in version control.

## Common mistakes

- **Unquoted variables.** `rm -rf $DIR/*` with an empty `DIR` deletes from the root. Quote, and use `${DIR:?}` to fail if it is unset or empty.
- **Ignoring pipe failures.** Without `pipefail`, `curl ... | tar x` reports success when the download fails.
- **Parsing `ls` output or JSON with `grep`.** Use globs for files and `jq` for JSON.
- **Scripts that only work once.** A re-run after a half-failure creates duplicates or errors. Converge, do not append.
- **A 600-line Bash script.** It has no tests and nobody dares change it. Rewrite it in Python.

## Summary

- `set -euo pipefail`, quote everything, and run ShellCheck.
- `trap` for clean-up and error reporting.
- grep, sed, awk, sort and jq cover most text and JSON work.
- Switch to Python (or Go for shipped binaries) when logic, data or tests appear.
- Make automation idempotent, with a dry run, and keep secrets out of arguments.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Brian W. Kernighan and Rob Pike, *The Unix Programming Environment* (Prentice Hall, 1984). Still the clearest explanation of the pipes-and-filters way of working.
- Al Sweigart, [*Automate the Boring Stuff with Python*](https://automatetheboringstuff.com/) (No Starch Press), free to read online.
- Greg's Wiki, [BashPitfalls](https://mywiki.wooledge.org/BashPitfalls): the bugs everyone writes once.

### Watch

- MIT, [The Missing Semester: Shell Tools and Scripting](https://missing.csail.mit.edu/2020/shell-tools/).

### Reference

- GNU, [Bash Reference Manual](https://www.gnu.org/software/bash/manual/).
- [ShellCheck](https://www.shellcheck.net/) and its [wiki](https://www.shellcheck.net/wiki/) of explained warnings.
- [jq manual](https://jqlang.org/manual/).
