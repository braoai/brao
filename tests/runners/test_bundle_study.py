"""Internal regression tests for grouped messages, matched histories and decisions."""

import json
from functools import partial

import pytest
from ruamel.yaml import YAML

from brao.calibration import brief_study
from brao.calibration import bundle_study as bundling
from brao.calibration.bundle_design import bundle_panel, comparisons, feasibility, fixed_order
from brao.calibration.company_check import saved_check_plan
from brao.calibration.order_catalog import catalog
from brao.errors import BudgetCapReached, ConfigError
from tests.runners.module_studies import set_topics
from tests.runners.research_cases import bundle_study
from tests.runners.test_buyer_modes import buyer  # noqa: F401


def three(path):
    yaml = YAML()
    data = yaml.load(path)
    set_topics(
        data,
        "Which analytics tool?",
        {"r1": "EU only.", "r2": "Need Okta.", "r3": "Retain 90 days."},
        "Recommend one?",
    )
    data["buyer_mode"] = "scripted"
    with path.open("w") as stream:
        yaml.dump(data, stream)


def saved(out, focused=False, *, bundle=False):
    files = [
        f
        for f in out.glob("bundle-*_report.json")
        if ("-pair-" in f.name) == focused and f.name.endswith("-pairs_report.json") == bundle
    ]
    assert len(files) == 1
    return json.loads(files[0].read_text())


def test_preview_names_every_pair_and_prices_different_decisions(buyer):  # noqa: F811
    path, out, calls = buyer
    three(path)
    preview = partial(bundle_study, path, budget_usd=30, dry_run=True)
    text = preview(order_mode="all")
    assert "90% simultaneous confidence" in text
    assert "Bundling budget $30.00" in text
    assert "eligible reviewed order" in text
    assert all(pair in text for pair in ("r1,r2", "r1,r3", "r2,r3"))
    assert "changed message positions 1, 2" in text
    assert "Within ±10 pp" in text
    focused = preview(order_mode="all", bundle_pair="r3,r1", budget_usd=10)
    assert "4 eligible orders" in focused
    assert "128 pairs/order" in focused
    assert "over available budget at this price" in focused
    assert "If every pair agrees: ±" in focused
    assert "r1,r2" not in focused
    assert not out.exists()
    assert not any(calls.values())
    strict = preview(confidence=95)
    assert "95% simultaneous confidence" in strict
    assert "95% simultaneous confidence across these paired comparisons" in strict
    with pytest.raises(ConfigError, match="distinct"):
        preview(bundle_pair="r2,r2", budget_usd=2)


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_focused_real_layouts_share_only_matching_history_and_keep_receipts(buyer, box):  # noqa: F811
    path, out, calls = buyer
    three(path)
    collect = partial(bundle_study, path, order_mode="all", box=box, bundle_pair="r1,r2", jobs=1)
    text = collect(budget_usd=15, approve_usd=8, one_block=True)
    assert "Focused" in text
    data = saved(out, True)
    result = data["bundling"]
    assert result["complete_pairs"] == 4
    assert data["design"]["confidence"] == 90
    assert result["event_alpha"] == pytest.approx(0.10 / 8)
    q = result["comparisons"][0]
    assert q["decision"] == "unresolved"
    assert q["difference_pp"] == 0
    assert all(
        o["assigned_pairs"] == o["separate_recommended"] == o["grouped_recommended"] == 1
        for o in q["by_order"]
    )
    runs = set()
    for a, b in zip(result["receipts"][::2], result["receipts"][1::2], strict=True):
        assert a["pair_id"] == b["pair_id"]
        assert (a["layout"], b["layout"]) == ("separate", "grouped")
        assert len(a["turns"]) == 4
        assert len(b["turns"]) == 3
        left = {r["run_key"] for r in a["turns"]}
        right = {r["run_key"] for r in b["turns"]}
        assert len(left & right) == (data["design"]["orders"][a["order"]][0] == "r3")
        assert runs.isdisjoint(left | right)
        runs |= left | right
    assert sum(r["cost_usd"] for r in result["receipts"]) == pytest.approx(data["stage_spent_usd"])
    before = {name: len(v) for name, v in calls.items()}
    collect(report_only=True)
    assert before == {name: len(v) for name, v in calls.items()}
    assert saved(out, True)["bundling"]["receipts"] == result["receipts"]


def test_partial_pair_resumes_without_buying_or_counting_first_arm_twice(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    collect = partial(bundle_study, path, order_mode="all", jobs=1, bundle_pair="r1,r2")
    original = bundling.observe
    steps = 0

    async def interrupted(*args, **kwargs):
        nonlocal steps
        steps += 1
        if steps == 2:
            raise BudgetCapReached("fixture stopped between layouts")
        return await original(*args, **kwargs)

    monkeypatch.setattr(bundling, "observe", interrupted)
    with pytest.raises(BudgetCapReached, match="between layouts"):
        collect(budget_usd=8, approve_usd=8)
    interrupted_result = saved(out, True)["bundling"]
    assert len(interrupted_result["receipts"]) == 1
    assert interrupted_result["complete_pairs"] == 0
    assert interrupted_result["comparisons"][0]["by_order"] == []
    before = len(calls["bb"])
    collect(report_only=True)
    assert len(calls["bb"]) == before
    monkeypatch.setattr(bundling, "observe", original)
    collect(one_block=True, approve_usd=4)
    result = saved(out, True)["bundling"]
    assert result["complete_pairs"] == 2
    assert result["receipts"][0] == interrupted_result["receipts"][0]
    assert result["comparisons"][0]["complete_per_order"] == 1


def test_best_case_small_floor_for_four_orders():
    limits = feasibility(0.05 / (2 * 4), 10)
    assert limits["small_min_repeats"] == limits["small_attainable_repeats"] == 128
    assert 4 * limits["small_min_repeats"] * 0.24 == pytest.approx(122.88)
    assert limits["directional_min_repeats"] < 32
    tight = feasibility(0.05 / 8, 0.02)
    assert tight["small_min_repeats"] < tight["small_attainable_repeats"]


def test_representative_covers_only_adjacent_pairs_in_the_source_order(buyer):  # noqa: F811
    path, _, _ = buyer
    three(path)
    cfg, study = brief_study.load_briefs(path)
    base = catalog(cfg, study, "openai", "bb", None, None, None)
    panel = bundle_panel(base, None, {})
    original = ("r3", "r1", "r2")
    chosen = fixed_order(base.orders, original, None)
    assert chosen == {
        "order": list(original),
        "reviewed_orders": 6,
        "nonadjacent_pairs": [["r2", "r3"]],
    }
    local = comparisons(panel, [original])
    assert {tuple(row["pair"]) for row in local} == {("r1", "r2"), ("r1", "r3")}
    assert all(row["orders"] == [base.orders.index(original)] for row in local)
    assert all(len(row["orders"]) == 4 for row in comparisons(panel, base.orders))


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_default_fixed_has_local_evidence_and_a_two_mode_price_preview(buyer, box, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    three(path)
    collect = partial(bundle_study, path, box=box)
    text = collect(budget_usd=5, dry_run=True)
    assert "Order mode: fixed" in text
    assert "r1 → r2 → r3" in text
    assert "Nonadjacent in this order: r1+r3" in text
    assert "fixed | r1+r2 | first block 1" in text
    assert "all | r1+r2 | first block 4" in text
    assert not out.exists()
    assert not any(calls.values())
    bad = partial(collect, bundle_pair="r1,r3", budget_usd=5)
    preview = bad(dry_run=True)
    assert "nonadjacent in every fixed order" in preview
    assert "all | r1+r3" in preview
    assert not any(calls.values())
    assert not list(out.glob("*_report.json"))
    with pytest.raises(ConfigError, match="--orders all"):
        bad()
    collect(budget_usd=5, one_block=True)
    first = saved(out, bundle=True)
    assert first["stage"].endswith("-fixed-pairs")
    assert first["bundling"]["event_alpha"] == pytest.approx(0.1 / 4)
    assert first["bundling"]["complete_pairs"] == 1
    assert first["design"]["bundling"]["representative"]["order"] == ["r1", "r2", "r3"]
    assert {tuple(q["pair"]) for q in first["bundling"]["comparisons"]} == {
        ("r1", "r2"),
        ("r2", "r3"),
    }

    def forbid_selection(*args):
        pytest.fail("resume must use the saved order")

    monkeypatch.setattr(bundling, "fixed_order", forbid_selection)
    collect(one_block=True)
    again = saved(out, bundle=True)
    assert again["design"] == first["design"]
    assert again["bundling"]["receipts"][:2] == first["bundling"]["receipts"]
    assert again["bundling"]["complete_pairs"] == 2


def test_all_and_fixed_have_independent_journals_and_share_only_prices(buyer):  # noqa: F811
    path, out, calls = buyer
    three(path)
    collect = partial(bundle_study, path, bundle_pair="r1,r2")
    collect(order_mode="all", budget_usd=10, one_block=True)
    first_all = saved(out, True)
    assert first_all["design"]["bundling"]["order_mode"] == "all"
    assert first_all["bundling"]["complete_pairs"] == 4
    collect(one_block=True)
    old = saved(out, True)
    assert old["stage"] == first_all["stage"]
    assert old["bundling"]["complete_pairs"] == 8
    assert old["bundling"]["receipts"][:8] == first_all["bundling"]["receipts"]
    before = {k: len(v) for k, v in calls.items()}
    preview = collect(order_mode="fixed", budget_usd=5, dry_run=True)
    assert "If every pair agrees, 64 pairs" in preview
    assert "If every pair agrees, 512 pairs" in preview
    assert "2 priced pairs cover 1/1 orders" in preview
    assert "8 priced pairs cover 4/4 orders" in preview
    assert before == {k: len(v) for k, v in calls.items()}
    _, study = brief_study.load_briefs(path)
    fixed_stage = old["stage"].replace("-pair-", "-fixed-pair-")
    assert saved_check_plan(study, fixed_stage) is None
    collect(order_mode="fixed", budget_usd=5, one_block=True)
    reports = [json.loads(p.read_text()) for p in out.glob("*_report.json")]
    local = next(r for r in reports if "-fixed-pair-" in r["stage"])
    assert local["bundling"]["complete_pairs"] == 1
    assert local["bundling"]["event_alpha"] == pytest.approx(0.05)
    assert sum(r["pairs"] for r in local["prices"]["matched_pair_history"]) == 8
    assert local["stage_spent_usd"] == pytest.approx(
        sum(r["cost_usd"] for r in local["bundling"]["receipts"])
    )
    old_keys = {t["run_key"] for r in old["bundling"]["receipts"] for t in r["turns"]}
    assert not old_keys.intersection(
        t["run_key"] for r in local["bundling"]["receipts"] for t in r["turns"]
    )
    with pytest.raises(ConfigError, match="Both order modes"):
        collect(report_only=True)
    collect(order_mode="all", report_only=True)
    restored = json.loads((out / (old["stage"] + "_report.json")).read_text())
    assert restored["bundling"]["receipts"] == old["bundling"]["receipts"]
    assert restored["stage_spent_usd"] == old["stage_spent_usd"]


def test_automatic_handoff_freezes_even_if_first_pair_exceeds_budget(buyer):  # noqa: F811
    path, out, calls = buyer
    three(path)
    calls_before = {k: len(v) for k, v in calls.items()}
    bundle_study(path, budget_usd=0.001)
    first = saved(out, bundle=True)
    assert first["bundling"]["frozen"]
    assert first["bundling"]["complete_pairs"] == 0
    assert calls_before == {k: len(v) for k, v in calls.items()}
    bundle_study(path, budget_usd=6, one_block=True)
    second = saved(out, bundle=True)
    assert second["bundling"]["complete_blocks"] == 1
    assert [r["orders"] for r in first["bundling"]["comparisons"]] == [
        r["orders"] for r in second["bundling"]["comparisons"]
    ]


@pytest.mark.parametrize("focused", [False, True])
def test_unknown_block_can_resume(buyer, monkeypatch, focused):  # noqa: F811
    path, out, calls = buyer
    collect = partial(
        bundle_study, path, order_mode="all", bundle_pair="r1,r2" if focused else None
    )

    async def unknown(path, c, ledger, start, index, *args, **kwargs):
        return {"order": index, "outcome": "unknown", "turns": [], "routing": [], "cost_usd": 0}

    with monkeypatch.context() as patch:
        patch.setattr(bundling, "observe", unknown)
        collect(budget_usd=12)
    first = saved(out, focused, bundle=not focused)
    assert first["status"].startswith("no priced or observable")
    assert first["bundling"]["frozen"]
    assert not any(calls.values())
    collect(one_block=True)
    second = saved(out, focused, bundle=not focused)
    assert second["bundling"]["complete_blocks"] == 2
    assert second["bundling"]["comparisons"][0]["by_order"][0]["unknown_pairs"] == 1
    original = first["bundling"]["receipts"]
    assert second["bundling"]["receipts"][: len(original)] == original
