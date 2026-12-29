from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from twinshield.audit.jsonl import verify_run
from twinshield.core.config import RunConfig
from twinshield.core.runner import open_source, run
from twinshield.report.compare import make_compare
from twinshield.report.pareto import make_pareto
from twinshield.report.tables import make_report
from twinshield.sources.fixture import make_fixture


def cmd_fixture(args) -> int:
    make_fixture(args.out)
    print(f"wrote fake dataset to {args.out}")
    return 0


def cmd_check(args) -> int:
    source = open_source(RunConfig.from_yaml(args.config).source)
    seen: dict[int, set[str]] = {}
    for camera in source.cameras:
        frames = boxes = 0
        for clip in source.clips(camera):
            frames += len(clip)
            for found in clip.boxes:
                boxes += len(found)
                for box in found:
                    if box.person_id is not None:
                        seen.setdefault(box.person_id, set()).add(camera)
        print(f"{camera}: {frames} frames, {boxes} boxes")
    shared = sum(len(cameras) > 1 for cameras in seen.values())
    print(f"{len(seen)} people, {shared} seen in more than one camera")
    if not shared:
        print("linkage cannot be measured on this data", file=sys.stderr)
        return 1
    return 0


def cmd_run(args) -> int:
    code = 0
    for path in args.configs:
        run_dir = run(RunConfig.from_yaml(path))
        print(run_dir)
        results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        for metric in results["metrics"]:
            if metric["status"] == "failed":
                print(f"  {metric['name']} failed: {metric['note']}", file=sys.stderr)
                code = 1
    return code


def cmd_report(args) -> int:
    return write(make_report(args.runs), args)


def cmd_pareto(args) -> int:
    return write(make_pareto(args.runs, args.utility), args)


def cmd_compare(args) -> int:
    return write(make_compare(args.first, args.second), args)


def write(text: str, args) -> int:
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


def cmd_verify(args) -> int:
    ok = verify_run(args.run)
    print("audit log is intact" if ok else "audit log was changed")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="twinshield")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("fixture", help="make a small fake dataset")
    p.add_argument("out", type=Path)
    p.set_defaults(func=cmd_fixture)

    p = commands.add_parser("check", help="count frames, boxes and people in a dataset")
    p.add_argument("config", type=Path)
    p.set_defaults(func=cmd_check)

    p = commands.add_parser("run", help="anonymize, attack and score")
    p.add_argument("configs", type=Path, nargs="+")
    p.set_defaults(func=cmd_run)

    p = commands.add_parser("report", help="print a table of all runs")
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_report)

    p = commands.add_parser("pareto", help="compare leakage against utility")
    p.add_argument("runs", type=Path)
    p.add_argument("--utility", default="detection.relative")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_pareto)

    p = commands.add_parser("compare", help="test if one run leaks less than another")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_compare)

    p = commands.add_parser("verify", help="check the audit log of a run")
    p.add_argument("run", type=Path)
    p.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
