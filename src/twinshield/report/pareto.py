from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from twinshield.report.tables import load_runs


@dataclass(frozen=True)
class Point:
    run: str
    leakage: float
    attack: str
    utility: float
    # linking by position works the same for every method that leaves people where they are
    position: float | None = None


def best_points(points: list[Point]) -> set[Point]:
    """Keep a point if no other one leaks less and is at least as useful, or the reverse."""

    def beats(a: Point, b: Point) -> bool:
        no_worse = a.leakage <= b.leakage and a.utility >= b.utility
        return no_worse and (a.leakage < b.leakage or a.utility > b.utility)

    return {p for p in points if not any(beats(q, p) for q in points)}


def make_pareto(runs_dir: Path, utility: str) -> str:
    """Each run is judged by its strongest appearance attack, not by the average."""
    points, skipped, attacks = [], [], {}
    for data, metrics in load_runs(runs_dir):
        leaks = {n: m for n, m in metrics.items() if n.endswith(".leakage")}
        position = leaks.pop("trajectory.leakage", None)
        # a run with a failed attack would look safer than it is
        complete = leaks and all(m.status == "ok" for m in metrics.values())
        if not complete or utility not in metrics:
            skipped.append(data["run_id"])
            continue
        name = max(leaks, key=lambda n: leaks[n].value)
        points.append(
            Point(
                data["run_id"],
                leaks[name].value,
                name.split(".")[0],
                metrics[utility].value,
                position.value if position else None,
            )
        )
        attacks[data["run_id"]] = frozenset(leaks)
    if not points:
        raise ValueError(f"no complete run has both a leakage score and {utility}")
    if len(set(attacks.values())) > 1:
        raise ValueError("the runs did not face the same attacks, so they cannot be compared")
    best = best_points(points)
    lines = [
        f"| run | worst appearance leakage | strongest attack | {utility} | best trade-off "
        "| position leakage |",
        "|---" * 6 + "|",
    ]
    for p in sorted(points, key=lambda p: p.leakage):
        mark = "yes" if p in best else "no"
        place = "not_run" if p.position is None else f"{p.position:.3f}"
        lines.append(
            f"| {p.run} | {p.leakage:.3f} | {p.attack} | {p.utility:.3f} | {mark} | {place} |"
        )
    if skipped:
        lines += ["", "Left out because a score is missing or failed:", ""]
        lines += [f"- {run}" for run in skipped]
    return "\n".join(lines) + "\n"
