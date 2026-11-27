import itertools

import pytest

from uav_mlops.data.splits import SplitError, group_split

CLASSES = ["a", "b", "c"]
FRAC = {"train": 0.6, "val": 0.1, "test": 0.3}


def _groups(n, per=10):
    return {f"g{i:02d}": dict.fromkeys(CLASSES, per) for i in range(n)}


def test_every_group_assigned_exactly_once_and_totals_consistent():
    groups = _groups(8)
    res = group_split(groups, FRAC, CLASSES, seed=1)
    assert set(res.assignment) == set(groups)
    assert set(res.assignment.values()) == set(FRAC)
    assert sum(res.totals.values()) == sum(sum(g.values()) for g in groups.values())
    for s in FRAC:
        manual = sum(sum(groups[g].values()) for g, sp in res.assignment.items() if sp == s)
        assert res.totals[s] == manual
    assert res.method == "exhaustive"


def test_result_is_optimal_against_brute_force():
    groups = {
        "g0": {"a": 30, "b": 5, "c": 5},
        "g1": {"a": 10, "b": 20, "c": 5},
        "g2": {"a": 5, "b": 5, "c": 40},
        "g3": {"a": 12, "b": 12, "c": 12},
        "g4": {"a": 3, "b": 9, "c": 2},
    }
    res = group_split(groups, FRAC, CLASSES, seed=0)
    total = sum(sum(g.values()) for g in groups.values())
    names = list(FRAC)
    best = min(
        sum(
            abs(
                sum(sum(groups[g].values()) for g, i in zip(sorted(groups), assign, strict=True) if i == k) / total
                - FRAC[names[k]]
            )
            for k in range(3)
        )
        for assign in itertools.product(range(3), repeat=5)
        if len(set(assign)) == 3
        and all(
            sum(groups[g][c] for g, i in zip(sorted(groups), assign, strict=True) if i == k) >= 1
            for k in range(3)
            for c in CLASSES
        )
    )
    assert res.objective == pytest.approx(best)


def test_deterministic_for_same_seed():
    groups = _groups(8)
    assert (
        group_split(groups, FRAC, CLASSES, seed=3).assignment == group_split(groups, FRAC, CLASSES, seed=3).assignment
    )


def test_equal_groups_reach_close_fractions():
    res = group_split(_groups(10), FRAC, CLASSES)
    assert abs(res.achieved_fractions["train"] - 0.6) < 0.01
    assert abs(res.achieved_fractions["test"] - 0.3) < 0.01


def test_class_coverage_infeasible_raises_with_diagnostics():
    groups = _groups(4)
    for g in groups:
        groups[g]["c"] = 0
    groups["g00"]["c"] = 5  # class c exists only in one group -> cannot be in 3 splits
    with pytest.raises(SplitError, match=r"Groups containing each class"):
        group_split(groups, FRAC, CLASSES)


def test_relaxed_coverage_reports_missing_classes():
    groups = _groups(4)
    for g in groups:
        groups[g]["c"] = 0
    groups["g00"]["c"] = 5
    res = group_split(groups, FRAC, CLASSES, require_all_classes=False)
    assert any("c" in miss for miss in res.missing_classes.values())


def test_min_per_class_enforced():
    # 3 groups -> exactly one group per split -> only 1 sample per class in each split
    with pytest.raises(SplitError):
        group_split(_groups(3, per=1), FRAC, CLASSES, min_per_class=2)
    # 6 groups: some split gets >= 2 groups, but with 1 sample/group the smallest split may still have 1
    ok = group_split(_groups(6, per=1), FRAC, CLASSES, min_per_class=2)
    assert all(n >= 2 for per in ok.counts.values() for n in per.values())


@pytest.mark.parametrize(
    "fractions",
    [
        {"train": 1.0},
        {"train": 0.5, "test": 0.4},
        {"train": 1.2, "test": -0.2},
        {"a": 0.5, "b": 0.5, "c": 0},
    ],
)
def test_invalid_fractions(fractions):
    with pytest.raises(SplitError):
        group_split(_groups(4), fractions, CLASSES)


def test_too_few_groups_and_empty_data():
    with pytest.raises(SplitError, match="cannot fill"):
        group_split(_groups(2), FRAC, CLASSES)
    with pytest.raises(SplitError, match="no samples"):
        group_split({f"g{i}": dict.fromkeys(CLASSES, 0) for i in range(4)}, FRAC, CLASSES)


def test_greedy_path_for_many_groups_still_respects_constraints():
    groups = _groups(14, per=5)
    res = group_split(groups, FRAC, CLASSES)
    assert res.method == "greedy"
    assert set(res.assignment) == set(groups) and set(res.assignment.values()) == set(FRAC)
    assert not res.missing_classes
    assert abs(res.achieved_fractions["train"] - 0.6) < 0.1


def test_tie_break_depends_on_seed_but_stays_valid():
    groups = _groups(6)
    outcomes = {tuple(sorted(group_split(groups, FRAC, CLASSES, seed=s).assignment.items())) for s in range(12)}
    assert len(outcomes) > 1  # symmetric groups -> ties resolved by seed
    for o in outcomes:
        assert set(dict(o).values()) == set(FRAC)
