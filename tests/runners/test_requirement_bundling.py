from brao.calibration.requirement_bundling import bundling_results
from brao.category.dialogues import BuyerTurn


def test_matched_layouts_respect_order_assignment_pruning_and_missingness():
    turns = [
        BuyerTurn("one", name, len(groups) + 1, "Recommend?", True, requirement_groups=groups)
        for name, groups in (
            ("early", (("a",), ("b", "c"))),
            ("late", (("a", "b"), ("c",))),
            ("early_rev", (("c",), ("b", "a"))),
            ("late_rev", (("c", "b"), ("a",))),
            ("unmatched", (("b",), ("a", "c"))),
        )
    ]
    endpoints = {t.id: t for t in turns}
    design = {
        "dialogues": endpoints,
        "briefs": {"one": {"schedules": {"early": []}}},
        "confidence": 90,
    }
    statuses = [
        ["pruned", "recommended", "recommended", "recommended"],
        ["recommended", "not_recommended", "unknown", "recommended"],
        [None, None, None, "not_recommended"],
        [None, None, None, "recommended"],
        [None] * 4,
    ]
    rows = [
        {
            "brief": "one",
            "scenario": t.scenario,
            "harness": "bb",
            "dialogues": [{"repeat": i, "final_outcome": s} for i, s in enumerate(outcomes) if s],
        }
        for t, outcomes in zip(turns, statuses, strict=True)
    ]
    point = {
        "rounds": 4,
        "final_outcomes": rows,
        "assignments": [[turns[0].id, turns[1].id]] * 3 + [list(endpoints)],
    }
    (result,) = bundling_results(endpoints, design, point)
    assert result["baseline_layout"] == [1, 2]
    assert result["comparison_layout"] == [2, 1]
    assert result["independent_rounds"] == 4
    assert result["assigned_pairs"] == 5
    assert result["unknown_pairs"] == 1
    assert result["difference_pp"] is None
    first, reverse = result["orders"]
    assert first["order"] == ["a", "b", "c"]
    assert first["gains"] == first["losses"] == 1
    assert reverse["difference_pp"] == 100
    rows[1]["dialogues"][2]["final_outcome"] = "recommended"
    (complete,) = bundling_results(endpoints, design, point)
    assert complete["difference_pp"] == 50  # equal weight for the two common orders
    assert complete["interval_pp"][0] < 50 <= complete["interval_pp"][1]
    # A missing assigned reply, including a never-started path, remains unknown.
    rows[0]["dialogues"].pop(0)
    (incomplete,) = bundling_results(endpoints, design, point)
    assert incomplete["unknown_pairs"] == 1
    assert incomplete["interval_pp"][0] <= complete["interval_pp"][0]
    assert incomplete["interval_pp"][1] >= complete["interval_pp"][1]


def test_layouts_without_a_common_order_and_single_layout_default():
    first = BuyerTurn("one", "a", 2, "Recommend?", True, requirement_groups=(("x", "y"),))
    second = BuyerTurn("one", "b", 3, "Recommend?", True, requirement_groups=(("y",), ("x",)))
    endpoints = {t.id: t for t in [first, second]}
    point = {
        "rounds": 2,
        "final_outcomes": [
            {"brief": "one", "harness": "bb", "scenario": t.scenario, "dialogues": []}
            for t in endpoints.values()
        ],
    }

    def measure(ids, settings):
        design = {"dialogues": ids, "briefs": {"one": settings}, "confidence": 90}
        return bundling_results(endpoints, design, point)

    assert measure(endpoints, {"max_buyer_turns": 4}) == []
    assert measure([first.id], {"dialogue_lengths": [3, 4]}) == []
    (result,) = measure(endpoints, {"schedules": {"a": [], "b": []}})
    assert result["orders"] == []
    assert result["interval_pp"] is None
