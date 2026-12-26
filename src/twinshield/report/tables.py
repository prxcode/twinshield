from __future__ import annotations

import json
from pathlib import Path

from twinshield.core.types import Metric


def show(metric: Metric | None) -> str:
    if metric is None:
        return "not_run"
    if metric.status != "ok":
        return metric.status
    text = f"{metric.value:.3f}"
    if metric.ci_low is not None:
        text += f" ({metric.ci_low:.3f} to {metric.ci_high:.3f})"
    return text


def load_runs(runs_dir: Path) -> list[tuple[dict, dict[str, Metric]]]:
    runs = []
    for path in sorted(runs_dir.glob("*/results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append((data, {m["name"]: Metric(**m) for m in data["metrics"]}))
    if not runs:
        raise FileNotFoundError(f"no results.json found in {runs_dir}")
    return runs


def make_report(runs_dir: Path) -> str:
    """One row per run. Numbers come only from results.json files."""
    runs = load_runs(runs_dir)
    names = list(dict.fromkeys(name for _, metrics in runs for name in metrics))
    lines = [
        "| run | " + " | ".join(names) + " |",
        "|---" * (len(names) + 1) + "|",
    ]
    notes = []
    for data, metrics in runs:
        cells = [show(metrics.get(name)) for name in names]
        lines.append(f"| {data['run_id']} | " + " | ".join(cells) + " |")
        notes += [f"- {data['run_id']}, {m.name}: {m.note}" for m in metrics.values() if m.note]
    lines += ["", "Brackets show the 95% bootstrap interval over people."]
    if notes:
        lines += ["", "Notes:", "", *notes]
    return "\n".join(lines) + "\n"
