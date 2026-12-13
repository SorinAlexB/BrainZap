"""The command line: `python -m mltool <command> ...` (or `mltool <command> ...` once installed).

Exit codes: 0 success, 1 a failed check or a runtime failure (message on stderr), 2 a usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from mltool import mlib
from mltool.client import CallError, call_endpoint
from mltool.lint import lint_csv

OK, FAILED, USAGE = 0, 1, 2
LB_PER_KG = 2.20462


def _weight_kg(args: argparse.Namespace) -> float:
    return args.weight / LB_PER_KG if args.unit == "lb" else args.weight


def _emit(args: argparse.Namespace, payload: dict, text: str) -> None:
    print(json.dumps(payload, sort_keys=True) if args.json else text)


def cmd_predict(args: argparse.Namespace) -> int:
    bundle = mlib.load_model(args.model)
    value = mlib.predict(bundle, [_weight_kg(args)])
    _emit(args, {"weight": args.weight, "unit": args.unit, bundle["target"]: round(value, 2)},
          f"predicted {bundle['target']}: {value:.1f}")
    return OK


def cmd_retrain(args: argparse.Namespace) -> int:
    summary = mlib.retrain(args.data, args.target, args.out, alpha=args.alpha)
    _emit(args, summary, f"trained on {summary['rows']} rows, R2 {summary['r2']:.3f}; saved {args.out}")
    return OK


def cmd_lint(args: argparse.Namespace) -> int:
    findings = lint_csv(args.path)
    errors = [f for f in findings if f.level == "error" or args.strict]
    if args.json:
        print(json.dumps([f.as_dict() for f in findings], sort_keys=True))
    else:
        for f in findings:
            print(f"{f.level}: {f.check}: {f.message}")
        print(f"{len(findings)} finding(s), {len(errors)} counted as errors")
    return FAILED if errors else OK


def cmd_call(args: argparse.Namespace) -> int:
    answer = call_endpoint(args.url, [_weight_kg(args)], token=args.token, timeout=args.timeout)
    _emit(args, answer, "answer: " + json.dumps(answer["predictions"]))
    return OK


def cmd_check(args: argparse.Namespace) -> int:
    """Validate a model file written by chapter 14.7's `edge_graph` (needs that chapter's src/ on the path)."""
    try:
        from edge_check import check_graph
        from edge_graph import deserialize
    except ImportError:
        raise ValueError("`check` needs chapter 14.7's edge_graph and edge_check modules on PYTHONPATH") from None
    with open(args.path, "rb") as f:
        graph, inits = deserialize(f.read())
    problems = check_graph(graph, inits)
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)")
    return FAILED if problems else OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mltool", description="Train, query and check a small regression model.")
    sub = parser.add_subparsers(dest="command", metavar="command")

    def add_json(p: argparse.ArgumentParser) -> None:
        p.add_argument("--json", action="store_true", help="print machine-readable JSON instead of text")

    def add_weight(p: argparse.ArgumentParser) -> None:
        p.add_argument("--weight", type=float, required=True, help="body weight")
        p.add_argument("--unit", choices=["kg", "lb"], default="kg", help="unit of --weight (default: kg)")

    p = sub.add_parser("predict", help="predict from a saved model")
    add_weight(p)
    p.add_argument("--model", default="model.joblib", help="model file (default: model.joblib)")
    add_json(p)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("retrain", help="fit a new model from a CSV file")
    p.add_argument("--data", required=True, help="CSV file with a header row")
    p.add_argument("--target", required=True, help="name of the column to predict")
    p.add_argument("--out", default="model.joblib", help="where to save the model")
    p.add_argument("--alpha", type=float, default=1.0, help="ridge strength (default: 1.0)")
    add_json(p)
    p.set_defaults(func=cmd_retrain)

    p = sub.add_parser("lint", help="check a CSV file for structural problems")
    p.add_argument("path")
    p.add_argument("--strict", action="store_true", help="count warnings as errors")
    add_json(p)
    p.set_defaults(func=cmd_lint)

    p = sub.add_parser("call", help="ask a deployed model endpoint for a prediction")
    p.add_argument("--url", required=True, help="base URL, for example http://127.0.0.1:8000")
    p.add_argument("--token", default=os.environ.get("MLTOOL_TOKEN"), help="bearer token (default: $MLTOOL_TOKEN)")
    p.add_argument("--timeout", type=float, default=5.0, help="seconds to wait for an answer (default: 5)")
    add_weight(p)
    add_json(p)
    p.set_defaults(func=cmd_call)

    p = sub.add_parser("check", help="validate a model file from chapter 14.7")
    p.add_argument("path")
    p.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code (no sys.exit, so tests can call it directly)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:                  # argparse exits with 2 on a usage error and 0 after --help
        return int(e.code or 0)
    if not getattr(args, "func", None):
        parser.print_usage(sys.stderr)
        return USAGE
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, CallError, OSError) as e:
        print(f"mltool: error: {e}", file=sys.stderr)
        return FAILED
