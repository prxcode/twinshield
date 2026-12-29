from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DRAWS = 10000


def load(run_dir: Path) -> dict[str, dict[str, list[float]]]:
    found = json.loads((run_dir / "per_person.json").read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"{run_dir} has no attack that can be compared")
    return found


def leakages(people: dict[str, list[float]], draws: np.ndarray) -> np.ndarray:
    """First value is the real one, the others are for resampled people."""
    attack, raw, _ = np.array(list(people.values())).T
    return np.concatenate([[attack.sum() / raw.sum()], (draws @ attack) / (draws @ raw)])


def strongest(run: dict) -> str:
    return max(run, key=lambda name: leakages(run[name], np.zeros((0, len(run[name]))))[0])


def make_compare(first: Path, second: Path, seed: int = 0) -> str:
    """Difference in leakage between two runs, tested on the same people."""
    a, b = load(first), load(second)
    if set(a) != set(b):
        raise ValueError("the runs did not face the same attacks, so they cannot be compared")
    pairs = [(name, name, name) for name in a]
    pairs.append(("strongest", strongest(a), strongest(b)))
    lines = ["| attack | first | second | difference |", "|---|---|---|---|"]
    for label, one, two in pairs:
        shared = [p for p in a[one] if p in b[two]]
        # both runs get the same resampled people, so shared luck cancels out
        draws = np.random.default_rng(seed).multinomial(
            len(shared), np.full(len(shared), 1 / len(shared)), DRAWS
        )
        x, y = (leakages({p: run[p] for p in shared}, draws) for run in (a[one], b[two]))
        low, high = np.percentile((x - y)[1:], [2.5, 97.5])
        lines.append(
            f"| {label} | {x[0]:.3f} | {y[0]:.3f} | {x[0] - y[0]:.3f} ({low:.3f} to {high:.3f}) |"
        )
    lines += [
        "",
        f"first: {first.name}, second: {second.name}",
        "",
        "Brackets show the 95% bootstrap interval over people. "
        "The runs differ if it does not contain 0.",
    ]
    return "\n".join(lines) + "\n"
