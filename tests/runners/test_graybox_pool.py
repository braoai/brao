"""Pool regressions exercise the public CLI with offline provider doubles."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from brao.calibration.funnel_reader import read_funnel
from brao.calibration.graybox_sources import native_pool
from brao.errors import ConfigError
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import baseline_command, experiment, native_report  # noqa: F401
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def add_scenario(source):
    native = native_report(source)
    scenarios = native["agreement"]["scenarios"]
    extra = json.loads(json.dumps(scenarios["region"]["pairs"][1]).replace("native-", "extra-"))
    extra["pair"] = 1
    scenarios["other"] = {"pairs": [extra]}
    for key in ("texts", "web"):
        native[key].update({k.replace("native-", "extra-"): v for k, v in native[key].items()})
    source.write_text(json.dumps(native))


@pytest.mark.parametrize("kind", ["agreement", "ab"])
@pytest.mark.parametrize("weighting", ["equal", "repeats"])
def test_pool_cli_and_resume(experiment, kind, weighting):  # noqa: F811
    args, source, check, calls, _ = experiment
    directory = check.out
    if kind == "agreement":
        args, directory = baseline_command(args, source)
    add_scenario(source)
    args += ["--scenario", "other", "--pairs", 3]
    if weighting == "repeats":
        args += ["--weighting", weighting]
        if kind == "agreement":
            assert "No such option" in cli(*args, "--dry-run", code=2)
            assert not calls
            return
    assert (f"Pool · {weighting}" if kind == "ab" else "separate decisions by scenario") in cli(
        *args, "--dry-run"
    )
    assert not calls
    cli(*args, "--approve-usd", 10)
    path = next(directory.glob(f"graybox-{kind}-openai-*"))
    n = len(calls)
    cli(*args, "--report-only")
    assert n == len(calls)
    summary = json.loads(cli("report", "overview", path))
    assert summary["study_type"] == kind
    assert summary["scenarios"] == ["region", "other"]
    assert summary["design"]["scenarios"] == summary["scenarios"]
    # Rebuild a new interactive viewer from the exported JSON alone.
    standalone = source.parent / "export.json"
    standalone.write_bytes((path / "report.json").read_bytes())
    path = source.parent / "rebuilt"
    cli("report", "funnel", standalone, "--out", path)
    share = 0.5 if weighting == "equal" else 2 / 3
    if kind == "ab":
        assert summary["weighting"] == weighting
        assert summary["allocation"]["region"] == {"assigned": 2, "weight": share}
    else:
        assert "weighting" not in summary
        assert "weighting" not in summary["design"]
        assert summary["allocation"]["region"] == {"assigned": 2}
    sources = json.loads(
        cli("report", "sources", path, "--by-scenario", "--url", "https://example.org/identity")
    )
    assert sources["type"] == kind
    assert sources["source_selection"] == "replayed"
    assert sources["by_scenario"]["other"]["pairs"] == 1
    assert sources["pairs"] == 3
    [identity] = sources["urls"]
    left, right = ("native", "graybox") if kind == "agreement" else ("a", "b")
    assert identity[left]["total"]["source"] == 4
    assert identity[right]["total"]["source"] == 4
    assert identity[right]["total"]["requested"] is None
    assert identity[right]["total"]["returned"] == 4
    subset = json.loads(cli("report", "sources", path, "--scenario", "other", "--turn", 1))
    assert subset["pairs"] == 1
    pages = {page["url"]: page for page in subset["urls"]}
    assert pages["https://example.org/identity"][right]["total"]["source"] == 1
    if kind == "agreement":
        citation = pages["https://example.org/citation-only"]["native"]["total"]
        assert citation["linked"] == 1
        assert citation["source"] == 0
    command = ["report", "compare", path, "--turn", "final", "--dialogue-ids"]
    result = json.loads(cli(*command))
    assert [(p["pair"], p["scenario"]) for p in result["pair_outcomes"]] == [
        (1, "region"),
        (2, "other"),
        (3, "region"),
    ]
    selected = json.loads(cli(*command, "--scenario", "other"))
    assert [p["pair"] for p in selected["pair_outcomes"]] == [2]
    assert selected["pairs"] == 1
    if kind == "agreement":
        assert selected["primary_result"]["pairs"] == 1
        assert (
            selected["primary_result"]["decision"]
            == result["primary_result"]["by_scenario"]["other"]["decision"]
        )
    else:
        assert "primary_result" not in selected
    assert json.loads(cli("report", "compare", path, "--pair", 2))["scenario"] == "other"
    side = ["--box", "blackbox"] if kind == "agreement" else ["--arm", "a"]
    assert (
        json.loads(cli("report", "answer", path, "--pair", 2, "--turn", "final", *side))["scenario"]
        == "other"
    )
    contrast = "original_vs_native" if kind == "agreement" else "variant_vs_original"
    final = result["turns"]["final"]
    field = "boxes" if kind == "agreement" else "arms"
    assert field in selected["turns"]["final"]
    if kind == "ab":
        assert field in final
        assert (
            final[contrast]["difference_interval_pp"]
            == result["primary_result"]["difference_interval_pp"]
        )
    else:
        assert "difference_pp" not in result["primary_result"]
        assert "mae_pp" in final
        assert result["by_scenario"]["other"]["turns"] == selected["turns"]
        assert set(result["by_scenario"]["region"]["turns"]) == {"final"}
        alt = json.loads(cli(*command, "--confidence", 95))
        assert alt["primary_result"] == result["primary_result"]
        assert (
            alt["by_scenario"]["other"]["turns"]["final"][contrast]["difference_interval_pp"]
            != selected["turns"]["final"][contrast]["difference_interval_pp"]
        )
    if node := shutil.which("node"):
        viewer = Path("tests/calibration/scenario_funnel_browser.cjs")
        view = json.loads(subprocess.check_output([node, viewer, path, "graybox-pool"], text=True))
        assert "All scenarios" in view["caption"]
        assert view["selection"] == "other"
        assert view["restored"] == ""
        assert "Pair 2" in view["dialogues"]
        assert "Pair 1" not in view["dialogues"]
        assert "1/1" in view["one"] or "0/1" in view["one"]
        if kind == "ab":
            assert ("25%" if weighting == "equal" else "33.3%") in view["all"]
            assert view["original"] == ("+25 pp" if weighting == "equal" else "+33.3 pp")
            assert view["sensitivity"] == ("+15 pp" if weighting == "equal" else "+23.3 pp")
            assert view["selectedLift"] == "0 pp"
        else:
            assert "95% CI" in view["at95"]
            assert "dialogues with a repeat" in view["all"]
            assert "Exploratory" in view["at95"]
            assert "Hits@1" in view["rank"]
            assert "95% CI" in view["rank"]
    if kind == "ab":
        assert final[contrast]["difference_pp"] == pytest.approx(50 * share)
        assert final[field]["b"]["observed_bounds_pct"] == pytest.approx([50 * share] * 2)


def test_pooled_enumerate_replays_saved_prompts(order_snapshot):
    source = order_snapshot
    report = read_funnel(source)
    selectors = [",".join(order) for order in report.data["orders"]]
    names, rows, requested, _ = native_pool(source, selectors, "vendor", "Vendor", report)
    assert names == selectors
    assert len(rows) == 272
    assert requested["provider"] == "anthropic"
    assert len({r.number for r in rows}) == len(rows)
    assert len({r.source_number for r in rows}) == len(rows)
    for row in rows:
        assert row.final == 3
        assert len(row.turns) == 3
        assert row.turns[-1].closing
        assert not row.native_issue(require_sources=False)
        assert row.turns[0].modules[-1] == row.scenario.split(",")[0]
    with pytest.raises(ConfigError, match="complete assigned order"):
        native_pool(source, ["certification"], "vendor", "Vendor", report)


@pytest.mark.parametrize("weighting", ["equal", "repeats"])
def test_missing_scenarios_and_unknown_outcomes(weighting):
    from brao.calibration.graybox_report import primary_change
    from brao.calibration.graybox_sources import NativeDialogue, NativeTurn
    from brao.calibration.scenario_pool import ScenarioPool

    pool = ScenarioPool(("a", "b"), weighting)
    plan = {"metric": "recommended", "turn": "final"}
    rows = []
    for i in range(10):
        turn = NativeTurn(1, str(i), "Buyer?", False, (), (), False, True, "native")
        rows.append(NativeDialogue(i, (turn,), 1, scenario="a" if i < 9 else "b"))
    saved = {i: {"turns": {"1": {"a": {"recommended": i < 8}}}} for i in range(10) if i != 8}

    def estimate(sample):
        return primary_change(sample, saved, {}, plan, "agreement", 0.1, pool=pool)

    assert estimate(rows[:-1])["difference_interval_pp"] is None
    outcome = estimate(rows)
    assert outcome["difference_pp"] is None
    assert outcome["unknown"] == 1
    assert outcome["observed_difference_bounds_pp"] == pytest.approx(
        [400 / 9, 50] if weighting == "equal" else [80, 90]
    )


def test_pool_verifications_respect_assignments():
    from brao.calibration.graybox_format import scenario_view
    from brao.calibration.graybox_verification import attach_grades, query

    report = {
        "confidence": 90,
        "graybox": {
            "design": {"scenarios": ["s1", "s2"], "weighting": "equal", "comparison_kind": "ab"},
            "status": "Complete",
            "by_scenario": {"s1": {}, "s2": {}},
            "scenario_labels": {"s1": "first", "s2": "second"},
            "weighting": "equal",
        },
        "groups": [{"arm": "a"}, {"arm": "b"}],
        "dialogues": [{"pair": i, "scenario": "s1" if i < 3 else "s2"} for i in range(1, 4)],
    }
    rows = [
        {
            "dialogue_id": i,
            "status": "match" if i == 1 else "mismatch",
            "read": "final_answer",
            "rule": "price",
        }
        for i in range(6)
    ]
    attach_grades(report, {"rows": rows, "rules": {"price": {"name": "price"}}})
    grades = report["verification"]
    assert grades["cases"][0]["variant_vs_original"]["difference_pp"] == 25
    assert grades["cases"][0]["arms"]["b"]["observed_bounds_pct"] == [25, 25]
    subset = query(scenario_view(report, "s1"), None, None, None, 0, 10)
    assert subset["cases"][0]["variant_vs_original"]["difference_pp"] == 50
    assert len(subset["evidence"]["items"]) == 4

    # A study-wide check must wait for all planned strata, even if the
    # only graded scenario has a very clear result.
    report["dialogues"] = report["dialogues"][:2]
    attach_grades(report, {"rows": rows[:4], "rules": {"price": {"owner": "@study"}}})
    case = report["verification"]["cases"][0]
    assert case["allocation"]["s2"]["assigned"] == 0
    assert case["variant_vs_original"]["difference_interval_pp"] is None
    assert case["arms"]["b"]["observed_bounds_pct"] is None


def _top_up_seed(
    setup,
    monkeypatch,
    collection="scenarios",
    mode="scripted",
    kind="agreement",
    *,
    repeats=1,
    empty=False,
):
    from ruamel.yaml import YAML

    from brao.calibration.brief_study import load_briefs
    from tests.runners.test_graybox_review import fake_native

    args, _, check, replays, _ = setup
    path = args[args.index("--buyer-check") + 1]
    config = YAML().load(path)
    config["scenarios"]["first"] = [["opening", "r1"], "decision"]
    config["scenarios"]["second"] = [["opening", "r2"], "decision"]
    if empty:
        config["modules"]["compare"] = {"selection": "mentioned", "question": "Choose {options}?"}
        config["scenarios"]["second"] = ["compare"]
    YAML().dump(config, path)
    calls = fake_native(monkeypatch)
    if collection == "scenarios":
        names = ["first", "second"]
        seed_args = ["run", "scenarios", path, "--scenario", names[0], "--scenario", names[1]]
    else:
        names = ["r1,r2", "r2,r1"]
        seed_args = ["enumerate", path]
    _, study = load_briefs(path, paired_scenarios=names)
    out = study.calibration.resolve(study.cal.report.out)
    cli(
        *seed_args,
        "--buyer-mode",
        mode,
        "--provider",
        "openai",
        "--repeats",
        repeats,
        "--approve-usd",
        10,
    )
    seed = out.parents[1] / collection / mode
    if not seed.exists():
        seed = next(
            out.glob(
                "routes-openai-bb-*"
                if collection == "scenarios"
                else "orders-openai-bb-*/report.json"
            )
        )
    if kind == "agreement":
        args = ["run", "agreement", path, "--box", "graybox", "--native-report", seed]
    else:
        args = ["study", "test", args[2], "--graybox", seed, "--buyer-check", path]
        out = check.out
    args += ["--scenario", names[0], "--scenario", names[1]]
    return args, out, calls, replays, names


@pytest.mark.parametrize(
    ("collection", "mode"),
    [("scenarios", "scripted"), ("enumerate", "adaptive"), ("enumerate", "scripted")],
)
@pytest.mark.parametrize("kind", ["agreement", "ab"])
def test_pool_top_up_preserves_assignments(experiment, monkeypatch, collection, mode, kind):  # noqa: F811
    args, out, calls, replays, names = _top_up_seed(experiment, monkeypatch, collection, mode, kind)
    args += ["--method", "sequential", "--goal", "precision"]
    if kind == "agreement":
        args += ["--half-width-pp", 10]
    assert "Fresh native dialogues" in cli(*args, "--pairs", 4, "--dry-run")
    if kind == "agreement":
        from brao.calibration import graybox_native
        from brao.errors import BudgetCapReached

        acquire = graybox_native.acquire

        async def interrupted(*a, **kwargs):
            receipt = await acquire(*a, **kwargs)
            if kwargs.get("collect", True):
                raise BudgetCapReached("interrupted order")
            return receipt

        monkeypatch.setattr(graybox_native, "acquire", interrupted)
        assert "interrupted order" in cli(
            *args, "--pairs", 3, "--approve-usd", 15, "--budget-usd", 15
        )
        monkeypatch.setattr(graybox_native, "acquire", acquire)
        charged = len(calls), len(replays)
        cli(*args, "--report-only")
        partial = next(out.glob(f"graybox-{kind}-openai-*/report.json"))
        prefix = json.loads(partial.read_text())["dialogues"][-1]
        assert prefix["scenario"] == names[0]
        assert prefix["turns"]
        assert (len(calls), len(replays)) == charged

    cli(*args, "--pairs", 3, "--approve-usd", 15, "--budget-usd", 15)
    folder = next(out.glob(f"graybox-{kind}-openai-*"))
    assert json.loads(cli("report", "overview", folder))["new_native_starts"] == 1
    cli(*args, "--pairs", 4, "--approve-usd", 15, "--budget-usd", 15)
    report = json.loads((folder / "report.json").read_text())
    assert [row["scenario"] for row in report["dialogues"]] == names * 2
    assert report["graybox"]["buyer_mode"] == mode
    assert report["graybox"]["source_collection"] == collection
    if collection == "enumerate":
        for route in report["graybox"]["design"]["scenario_routes"].values():
            assert {"r1", "r2"} <= set(route["assigned_modules"])
    assert report["graybox"]["scenarios"] == names
    assert {row["source_dialogue"] for row in report["dialogues"]} == {0, 1, None}

    def prompts(pair):
        return [(t["question"], t["modules"]) for t in report["dialogues"][pair]["turns"]]

    for i in [0, 1]:
        assert prompts(i + 2) == prompts(i)
    initial = len(calls), len(replays)
    cli(*args, "--report-only")
    assert (len(calls), len(replays)) == initial
    if kind == "ab":
        with pytest.raises(ConfigError, match="frozen"):
            cli(*args, "--weighting", "repeats", "--dry-run")
    else:
        assert "No such option" in cli(*args, "--weighting", "repeats", "--dry-run", code=2)


def test_pool_stop_counts_pending_but_not_future_free_pairs(experiment, monkeypatch):  # noqa: F811
    from brao.calibration.graybox_context import PageSnapshots, SnapshotUnavailable

    args, source, _, calls, _ = experiment
    args, out = baseline_command(args, source)
    add_scenario(source)
    raw = json.loads(source.read_text())
    raw["agreement"]["scenarios"]["region"]["pairs"][1]["bb"] = {
        "outcome": "pruned",
        "turns": {"final": {"events": {"recommended": False}}},
    }
    source.write_text(json.dumps(raw))
    context = PageSnapshots.context

    async def delayed(self, turn):
        if turn.run_key == "native-1-2":
            raise SnapshotUnavailable("pending source")
        return await context(self, turn)

    monkeypatch.setattr(PageSnapshots, "context", delayed)
    # A deliberately wide margin stops at the first estimable prefix (two pairs).
    args += [
        "--jobs",
        1,
        "--scenario",
        "other",
        "--method",
        "sequential",
        "--goal",
        "equivalence",
        "--margin-pp",
        100,
    ]
    cli(*args, "--approve-usd", 10)
    path = next(out.glob("graybox-agreement-openai-*"))
    result = json.loads(cli("report", "overview", path))["primary_result"]
    assert result["pairs"] == 2
    assert result["unknown"] == 1
    assert result["decision"] == "Equivalent within margin"
    initial = len(calls)
    monkeypatch.setattr(PageSnapshots, "context", context)
    cli(*args, "--dry-run")
    cli(*args, "--approve-usd", 10)
    assert len(calls) == initial
    assert json.loads(cli("report", "overview", path))["primary_result"] == result


@pytest.mark.parametrize("jobs", [1, 2])
def test_sequential_skips_resolved_assignment_inside_total_pair_cap(experiment, monkeypatch, jobs):  # noqa: F811
    from brao.calibration import agreement_summary as agreement

    args, source, _, calls, _ = experiment
    args, folder = baseline_command(args, source)
    add_scenario(source)
    # "region" ends on its first pair. "other" has no further saved
    # pairs. The unused assignment must not be replayed on resume.
    args += ["--scenario", "other", "--method", "sequential", "--goal", "equivalence"]
    args += ["--jobs", jobs]
    actual = agreement.decision_summary

    def resolve_one(changes, plan, **kw):
        if changes["region"]["pairs"]:
            changes["region"]["difference_interval_pp"] = [-1, 1]
        return actual(changes, plan, **kw)

    monkeypatch.setattr(agreement, "decision_summary", resolve_one)
    cli(*args, "--pairs", 3, "--approve-usd", 10)
    path = next(folder.glob("graybox-agreement-*/report.json"))
    data = json.loads(path.read_text())
    assert [r["pair"] for r in data["dialogues"]] == [1, 2]
    assert data["graybox"]["stop_reason"] == "Native sample exhausted"
    first = data["graybox"]["primary_result"]
    assert first["unresolved_scenarios"] == ["other"]
    assert first["pairs"] == 2
    total = len(calls)
    cli(*args, "--pairs", 3, "--report-only")
    cli(*args, "--pairs", 3, "--approve-usd", 10)
    assert total == len(calls)
    assert json.loads(path.read_text())["graybox"]["primary_result"] == first


@pytest.mark.parametrize("preview_after_pause", [False, True])
def test_small_cap_only_quotes_reachable_seed_replays(experiment, monkeypatch, preview_after_pause):  # noqa: F811
    args, out, calls, _, _ = _top_up_seed(experiment, monkeypatch)
    before = len(calls)
    # The replay estimate is below the study's approval threshold. Having a
    # native collection plan available does not imply any new starts here.
    args += ["--goal", "equivalence", "--pairs", 2]
    if preview_after_pause:
        cli(*args, "--budget-usd", 0.6, "--approve-usd", 0)
        assert "Insufficient budget for next native pair" not in cli(*args, "--report-only")
    cli(*args)
    result = json.loads(next(out.glob("graybox-agreement-*/report.json")).read_text())["graybox"]
    assert result["completed_pairs"] == 2
    assert len(calls) == before


def test_sequential_top_up_stops_on_empty_routes(experiment, monkeypatch):  # noqa: F811
    from brao.calibration import graybox_native

    args, out, _, _, _ = _top_up_seed(experiment, monkeypatch, empty=True)
    acquire = graybox_native.acquire
    starts = []

    async def bounded(*a, **kwargs):
        starts.append(kwargs["scenario"])
        assert len(starts) < 24, "auto top-up cannot spend down its budget on empty starts"
        return await acquire(*a, **kwargs)

    monkeypatch.setattr(graybox_native, "acquire", bounded)
    args += [
        "--method",
        "sequential",
        "--goal",
        "equivalence",
        "--metric",
        "mentioned",
        "--margin-pp",
        1,
    ]
    cli(*args, "--approve-usd", 3, "--budget-usd", 3)
    path = next(out.glob("graybox-agreement-*/report.json"))
    panel = json.loads(path.read_text())["graybox"]
    assert "No buyer questions" in panel["stop_reason"]
    assert panel["primary_result"]["unresolved_scenarios"] == ["second"]
    cli(*args, "--pairs", panel["pairs"] + 1, "--approve-usd", 3)
    assert json.loads(path.read_text())["graybox"]["pairs"] == panel["pairs"] + 1


@pytest.mark.parametrize("margin", [91, 96, 98])
def test_recovered_snapshot_keeps_unfinished_native_at_cap(experiment, monkeypatch, margin):  # noqa: F811
    from brao.calibration import graybox, graybox_native
    from brao.calibration.graybox_context import SnapshotUnavailable
    from brao.errors import BudgetCapReached

    single = margin == 98
    args, out, calls, _, _ = _top_up_seed(experiment, monkeypatch, repeats=1 if single else 2)
    if single:
        args = args[:-2]
    cap = 2 if single else 5
    # With two matching seed pairs and a third pending pair the first
    # scenario clears a 96 pp margin, but needs recovery at 91 pp.
    args += [
        "--method",
        "sequential",
        "--goal",
        "equivalence",
        "--margin-pp",
        margin,
        "--pairs",
        cap,
        "--approve-usd",
        15,
    ]
    acquire = graybox_native.acquire
    dialogue, answer = graybox.Replay.dialogue, graybox.Replay.answer

    async def interrupted(*a, **kwargs):
        if margin == 91:
            await acquire(*a, **kwargs)
        raise BudgetCapReached("interrupted order")

    async def delayed(self, row, *a, **kwargs):
        if single or row.number == 1:
            raise SnapshotUnavailable("pending source")
        return await dialogue(self, row, *a, **kwargs)

    async def matching(self, row, turn, *a, **kwargs):
        reply, text, obs = await answer(self, row, turn, *a, **kwargs)
        reply["recommended"] = bool(turn.recommended)
        if margin == 96 and row.scenario == "second":
            reply["recommended"] = not reply["recommended"]
        return reply, text, obs

    monkeypatch.setattr(graybox.Replay, "answer", matching)
    with monkeypatch.context() as partial:
        partial.setattr(graybox.Replay, "dialogue", delayed)
        partial.setattr(graybox_native, "acquire", interrupted)
        assert "interrupted order" in cli(*args, "--budget-usd", 15)
    path = next(out.glob("graybox-agreement-*/report.json"))
    if single:
        with monkeypatch.context() as partial:
            partial.setattr(graybox_native, "acquire", interrupted)
            assert "interrupted order" in cli(*args)
    charged = len(calls)
    cli(*args)
    result = json.loads(path.read_text())["graybox"]
    if margin == 96:
        assert result["primary_result"]["unresolved_scenarios"] == ["second"]
        assert len(calls) == charged
        assert result["completed_pairs"] == 4
        assert result["pairs"] == 5
        args[args.index("--pairs") + 1] = 6
        cli(*args)
        rows = json.loads(path.read_text())["dialogues"]
        assert [row["pair"] for row in rows] == list(range(1, 7))
        assert rows[-1]["scenario"] == "second"
        return
    assert result["completed_pairs"] == result["pairs"] == cap
    assert result["status"] == result["primary_result"]["decision"] == "Equivalent within margin"


@pytest.mark.parametrize("collection", ["scenarios", "enumerate"])
def test_offline_agreement_reconstructs_fresh_pool(experiment, monkeypatch, collection, tmp_path):  # noqa: F811
    args, folder, calls, replays, names = _top_up_seed(
        experiment, monkeypatch, collection, kind="ab"
    )
    cli(*args, "--pairs", 5, "--method", "fixed", "--approve-usd", 20)
    parent = next(folder.glob("graybox-ab-*/report.json"))
    before = len(calls), len(replays)
    dest = tmp_path / "offline"
    query = ["report", "agreement", parent, "--native-report", args[4], "--out", dest]
    with pytest.raises(ConfigError, match="--ab-study"):
        cli(*query)
    cli(*query, "--ab-study", args[2], "--buyer-check", args[6])
    saved = json.loads((dest / "report.json").read_text())
    panel = saved["graybox"]
    assert panel["completed_pairs"] == 5
    assert panel["seed_pairs"] == 2
    assert set(panel["by_scenario"]) == set(names)
    assert set(panel["primary_result"]["by_scenario"]) == set(names)
    assert "weighting" not in panel["design"]
    assert [r["scenario"] for r in saved["dialogues"]] == names * 2 + names[:1]
    assert before == (len(calls), len(replays))
