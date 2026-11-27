"""Group-aware, deterministic dataset splitting.

AU-AIR frames are extracted at 5 per second from 8 videos, so near-duplicate frames exist. Splitting whole source
videos into train/val/test prevents that leakage. With so few groups the split is coarse; the search below finds the
assignment closest to the requested fractions (by sample count) and can require that every class appears in every
split. If that is impossible the function raises rather than silently degrading.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

EXHAUSTIVE_MAX_GROUPS = 12


class SplitError(ValueError):
    """Splitting is impossible or requested with invalid parameters."""


@dataclass
class SplitResult:
    assignment: dict[str, str]
    counts: dict[str, dict[str, int]]
    totals: dict[str, int]
    method: str
    objective: float
    achieved_fractions: dict[str, float] = field(default_factory=dict)
    missing_classes: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "assignment": dict(self.assignment),
            "counts": {s: dict(c) for s, c in self.counts.items()},
            "totals": dict(self.totals),
            "method": self.method,
            "objective": self.objective,
            "achieved_fractions": dict(self.achieved_fractions),
            "missing_classes": {k: list(v) for k, v in self.missing_classes.items()},
        }


def _validate_fractions(fractions: dict[str, float]) -> list[str]:
    if len(fractions) < 2:
        raise SplitError("need at least two splits")
    if any(f <= 0 for f in fractions.values()):
        raise SplitError(f"all split fractions must be > 0, got {fractions}")
    if abs(sum(fractions.values()) - 1.0) > 1e-6:
        raise SplitError(f"split fractions must sum to 1, got {sum(fractions.values())}")
    return list(fractions)


def _summarise(
    assign_idx: tuple[int, ...],
    groups: list[str],
    names: list[str],
    gcounts: dict[str, dict[str, int]],
    classes: list[str],
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    counts = {s: dict.fromkeys(classes, 0) for s in names}
    for g, si in zip(groups, assign_idx, strict=True):
        for c in classes:
            counts[names[si]][c] += gcounts[g].get(c, 0)
    totals = {s: sum(v.values()) for s, v in counts.items()}
    return counts, totals


def _feasible(counts: dict[str, dict[str, int]], require_all: bool, min_per_class: int) -> bool:
    if not require_all:
        return True
    return all(n >= min_per_class for per in counts.values() for n in per.values())


def group_split(
    group_class_counts: dict[str, dict[str, int]],
    fractions: dict[str, float],
    classes: list[str],
    seed: int = 42,
    require_all_classes: bool = True,
    min_per_class: int = 1,
) -> SplitResult:
    """Assign each group (e.g. source video) to exactly one split.

    ``group_class_counts[group][class]`` is the number of accepted samples. Deterministic for a given input and seed.
    """
    names = _validate_fractions(fractions)
    groups = sorted(group_class_counts)
    if len(groups) < len(names):
        raise SplitError(f"{len(groups)} group(s) cannot fill {len(names)} splits; every split needs >= 1 group")
    total = sum(sum(group_class_counts[g].values()) for g in groups)
    if total == 0:
        raise SplitError("no samples to split")

    target = np.array([fractions[s] for s in names])
    n_splits = len(names)

    def objective(totals: dict[str, int]) -> float:
        frac = np.array([totals[s] / total for s in names])
        return float(np.abs(frac - target).sum())

    best_obj = float("inf")
    tied: list[tuple[int, ...]] = []
    if len(groups) <= EXHAUSTIVE_MAX_GROUPS:
        method = "exhaustive"
        for assign in itertools.product(range(n_splits), repeat=len(groups)):
            if len(set(assign)) < n_splits:
                continue
            counts, totals = _summarise(assign, groups, names, group_class_counts, classes)
            if not _feasible(counts, require_all_classes, min_per_class):
                continue
            obj = objective(totals)
            if obj < best_obj - 1e-12:
                best_obj, tied = obj, [assign]
            elif abs(obj - best_obj) <= 1e-12:
                tied.append(assign)
    else:
        method = "greedy"
        order = sorted(groups, key=lambda g: (-sum(group_class_counts[g].values()), g))
        pos = {g: i for i, g in enumerate(groups)}
        running = dict.fromkeys(names, 0)
        chosen = [-1] * len(groups)
        for g in order:
            size = sum(group_class_counts[g].values())
            deficits = [target[i] * total - running[names[i]] for i in range(n_splits)]
            si = int(np.argmax(deficits))
            chosen[pos[g]] = si
            running[names[si]] += size
        assign = tuple(chosen)
        if len(set(assign)) == n_splits:
            counts, totals = _summarise(assign, groups, names, group_class_counts, classes)
            if _feasible(counts, require_all_classes, min_per_class):
                best_obj, tied = objective(totals), [assign]

    if not tied:
        presence = {c: sorted(g for g in groups if group_class_counts[g].get(c, 0) > 0) for c in classes}
        raise SplitError(
            "No assignment of groups to splits satisfies the constraints "
            f"(require_all_classes={require_all_classes}, min_per_class={min_per_class}). "
            f"Groups containing each class: {presence}. Relax the constraint explicitly in configs/dataset.yaml "
            "or obtain more groups."
        )

    rng = np.random.default_rng(seed)
    pick = tied[int(rng.integers(len(tied)))] if len(tied) > 1 else tied[0]
    counts, totals = _summarise(pick, groups, names, group_class_counts, classes)
    missing = {s: [c for c in classes if counts[s][c] == 0] for s in names}
    return SplitResult(
        assignment={g: names[i] for g, i in zip(groups, pick, strict=True)},
        counts=counts,
        totals=totals,
        method=method,
        objective=best_obj,
        achieved_fractions={s: totals[s] / total for s in names},
        missing_classes={s: m for s, m in missing.items() if m},
    )
