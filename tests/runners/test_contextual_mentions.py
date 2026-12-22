import asyncio
import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML
from sqlalchemy import select

from brao import cli as commands
from brao.answer import revisions
from brao.answer.mentions import RECOMMENDATION_RULE, alias_design, mentioned
from brao.budget.guard import spent
from brao.calibration import brief_control
from brao.calibration.branch_collection import recover_saved_extraction
from brao.calibration.brief_study import load_briefs
from brao.calibration.buyer_tree import Reply
from brao.calibration.company_check import bind_check_plan
from brao.calibration.dialogue_observations import stage_cost
from brao.calibration.funnel_graph import graph_snapshot
from brao.errors import ConfigError
from brao.llm.fake import FakeLLM
from brao.runners.blackbox.fake import FakeBlackBox
from brao.storage import schema as t
from brao.storage import storage_paths
from brao.storage.db import open_engine
from brao.storage.ledger import RunSpec
from tests.runners.research_cases import captured
from tests.runners.saved_dialogues import store_dialogues
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import cli


def graph(path):
    return json.loads(path.with_name("report.json").read_text())


@pytest.mark.parametrize(
    ("grade", "label"),
    [
        ({"recommended": True, "rank": 2}, "rank 2"),
        ({"recommended": True, "rank_bounds": [1, 2]}, "recommended (rank 1–2)"),
        ({"recommended": True}, "recommended (rank unknown)"),
        ({"recommended": False}, "not recommended"),
        ({"recommended": None}, "recommendation unknown"),
    ],
)
def test_control_recommendation_is_independent_of_position(grade, label):
    assert brief_control._reply_position({"status": "valid", **grade}) == label


def test_control_classifies_brand_roles_and_freezes_method(buyer, monkeypatch):  # noqa: F811
    path, out, _ = buyer
    data = YAML().load(path)
    data["control_repeats"] = 4
    with path.open("w") as f:
        YAML().dump(data, f)
    assert "aliases" in cli("plan", "mentions", path)
    assert "contextual" in cli("plan", "mentions", path, "--method", "contextual")
    answers = iter(
        [
            "A different Splunk in publishing.",
            "I ruled out Splunk.",
            "Try Splunk.",
            "An unclear Splunk.",
        ]
    )
    prompts = []
    buyer_messages = []

    def extract(model, env):
        def respond(prompt):
            prompts.append(prompt)
            body = prompt.split("<answer>\n", 1)[1].split("\n</answer>", 1)[0]
            assert '"products"' in prompt
            role = {
                "A different Splunk in publishing.": "absent",
                "I ruled out Splunk.": "ruled_out",
                "Try Splunk.": "recommended",
                "An unclear Splunk.": "unclear",
            }[body.removeprefix("[1] ")]
            return json.dumps(
                {
                    "products": [
                        {
                            "attributes": {
                                "product": "Splunk" if role not in ("absent", "unclear") else None
                            },
                            "name": "Splunk",
                            "role": role,
                            "rank": int(role == "recommended"),
                            "source": int(role not in ("absent", "unclear")),
                        }
                    ]
                }
            )

        return FakeLLM(respond)

    def black(provider):
        def respond(prompt):
            buyer_messages.append(prompt)
            return next(answers)

        return FakeBlackBox("openai", respond, model=provider.model, item=provider.model)

    monkeypatch.setattr(
        brief_control,
        "run_blackbox",
        partial(brief_control.run_blackbox, runner_factory=black, llm_factory=extract),
    )
    cli("check", "control", path)
    assert buyer_messages == [load_briefs(path, control_only=True)[0].context(data["control"])] * 4
    c = json.loads((out / "control_report.json").read_text())
    row = c["groups"][0]
    assert (row["mentioned"], row["mention_known"], row["mention_unknown"], row["recommended"]) == (
        2,
        3,
        1,
        1,
    )
    assert sorted(x["mention_evidence"]["role"] for x in row["answers"]) == [
        "absent",
        "recommended",
        "ruled_out",
        "unclear",
    ]
    html = graph(out / "control/funnel.html")
    assert html["mention_method"] == "contextual"
    counts = html["groups"][0]["nodes"][0]["visibility_counts"]["Mentioned"]
    assert (counts["yes"], counts["known"], counts["unknown"]) == (2, 3, 1)
    assert "interval_pct" in counts
    cli("check", "control", path, "--report-only")
    assert len(prompts) == 4
    assert all(p.count(RECOMMENDATION_RULE) == 1 for p in prompts)
    assert all(RECOMMENDATION_RULE not in q for q in buyer_messages)
    with pytest.raises(ConfigError, match="frozen"):
        cli("plan", "mentions", path, "--method", "aliases")
    assert YAML().load(path)["mention_method"] == "contextual"


def test_alias_study_keeps_its_original_method(buyer):  # noqa: F811
    path, _, _ = buyer
    cli("run", "scenarios", path, "--repeats", 1)
    with pytest.raises(ConfigError, match="frozen"):
        cli("plan", "mentions", path, "--method", "contextual")
    assert "aliases" in cli("plan", "mentions", path)
    assert "mention_method" not in YAML().load(path)


def test_versioned_buyer_revision_selects_only_frozen_replies_and_resumes(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer

    def control_runner(provider):
        return FakeBlackBox(
            "openai", lambda _: "We considered Splunk.", model=provider.model, item=provider.model
        )

    def control_llm(model, env):
        return FakeLLM(lambda _: '{"vendors":[{"name":"Splunk","outcome":"mentioned"}]}')

    monkeypatch.setattr(
        brief_control,
        "run_blackbox",
        partial(brief_control.run_blackbox, runner_factory=control_runner, llm_factory=control_llm),
    )
    cli("check", "control", path)
    store_dialogues(path)
    source_report = next(out.glob("orders-*_report.json"))
    original = json.loads(source_report.read_text())
    receipts = {t["run_key"]: t for r in original["receipts"] for t in r["turns"] if t["answered"]}
    controls = json.loads((out / "control_report.json").read_text())["groups"][0]["answers"]
    assert receipts
    assert controls
    snapshot = list(calls["bb"])
    cfg, study = load_briefs(path)
    engine = open_engine(storage_paths(study.calibration).db, read_only=True)
    branch_name = source_report.name.removesuffix("_report.json")
    bind_check_plan(
        study,
        "bundle-fixture-bundling",
        {"catalog": [], "templates": "separate-bundle-templates", "alpha": 0.1, "margin_pp": 10},
        save=True,
    )
    initial = spent(engine, cfg.name).total
    branch_spend = stage_cost(engine, cfg.name, branch_name)
    with engine.connect() as conn:
        selector_key = conn.scalar(
            select(t.runs.c.run_key).where(t.runs.c.phase == branch_name + "-selector")
        )
    assert selector_key
    prompts = []

    def classify(prompt):
        prompts.append(prompt)
        if "We considered Splunk." in prompt:
            return '{"products":[{"attributes": {"product": "Splunk"}, "name": "Splunk","role":"mentioned","source":1,"rank":0}]}'
        return '{"products":[{"attributes": {"product": "Splunk"}, "name": "Splunk","role":"recommended","source":1,"rank":1}]}'

    monkeypatch.setattr(
        revisions,
        "reextract",
        partial(revisions.reextract, llm_factory=lambda *_: FakeLLM(classify)),
    )
    args = [
        "answers",
        "reextract",
        path,
        "--stage",
        "enumerate",
        "--stage",
        "control",
        "--include-successful",
        "--mention-method",
        "contextual",
    ]
    before = cli(*args, "--dry-run")
    assert f"{len(receipts) + len(controls)}/{len(receipts) + len(controls)}" in before
    with pytest.raises(ConfigError, match="outside"):
        cli(*args, "--run-key", selector_key, "--dry-run")
    assert "Invalid value" in cli(*args, "--box", "wb", "--dry-run", code=2)
    assert not prompts
    assert not (out / "extractions").exists()
    cli(*args, "--approve-usd", "1")
    (revision_file,) = (out / "extractions").glob("*.json")
    revision = json.loads(revision_file.read_text())
    assert revision["definition"]["mention_method"] == "contextual"
    rows = {row["run_key"]: row for row in revision["results"]}
    assert set(rows) == receipts.keys() | {c["run_key"] for c in controls}
    for key, receipt in receipts.items():
        assert rows[key]["source_answer_blob"] == receipt["answer_blob"]
        assert rows[key]["mentioned"] is True
        assert rows[key]["rank"] == 1
    for control in controls:
        row = rows[control["run_key"]]
        assert row["source_answer_blob"] == control["answer_blob"]
        assert row["mentioned"] is True
        assert row["recommended"] is False
        assert row["mention_evidence"]["quote"] == "We considered Splunk."
    assert len(prompts) == len(rows)
    assert all('"products"' in p for p in prompts)
    assert all(p.count(RECOMMENDATION_RULE) == 1 for p in prompts)
    assert spent(engine, cfg.name).total == pytest.approx(initial + revision["usd"])
    assert revision["selected_revision_usd"] == pytest.approx(revision["usd"])
    assert stage_cost(engine, cfg.name, branch_name) == pytest.approx(branch_spend)
    assert json.loads(source_report.read_text()) == original
    assert "aliases" in cli("plan", "mentions", path)
    assert f"0/{len(rows)}" in cli(*args, "--approve-usd", "0")
    assert json.loads(revision_file.read_text())["selected_revision_usd"] == pytest.approx(
        revision["usd"]
    )
    assert len(prompts) == len(rows)
    assert snapshot == calls["bb"]
    engine.dispose()


def test_partial_reextraction_keeps_usable_grades_and_is_not_billed_again(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    store_dialogues(path)
    original = next(out.glob("orders-*_report.json"))
    frozen = original.read_bytes()
    before = len(calls["bb"])
    prompts = []

    def classify(prompt):
        prompts.append(prompt)
        return json.dumps(
            {
                "products": [
                    {
                        "attributes": {"product": "Unsupported"},
                        "name": "Unsupported",
                        "role": "recommended",
                        "source": 1,
                        "rank": 1,
                    },
                    {
                        "attributes": {"product": "Splunk"},
                        "name": "Splunk",
                        "role": "recommended",
                        "source": 1,
                        "rank": 2,
                    },
                ]
            }
        )

    monkeypatch.setattr(
        revisions,
        "reextract",
        partial(revisions.reextract, llm_factory=lambda *_: FakeLLM(classify)),
    )
    args = (
        "answers",
        "reextract",
        path,
        "--stage",
        "enumerate",
        "--box",
        "bb",
        "--include-successful",
        "--mention-method",
        "contextual",
        "--approve-usd",
    )
    cli(*args, "1")
    (revision_file,) = (out / "extractions").glob("*.json")
    revision = json.loads(revision_file.read_text())
    assert revision["partial"] == len(prompts) > 0
    for row in revision["results"]:
        assert row["status"] == "partial"
        assert row["recommended"] is row["mentioned"] is True
        assert row["rank"] is None
        assert row["rank_bounds"] == [1, 2]
    assert f"0/{len(prompts)}" in cli(*args, "0")
    assert len(prompts) == len(revision["results"])
    assert len(calls["bb"]) == before
    assert original.read_bytes() == frozen


def test_buyer_revision_uses_only_selected_box(buyer, monkeypatch):  # noqa: F811
    path, out, calls = buyer
    for box in ("bb", "wb"):
        store_dialogues(path, box, "scripted")
    expected = {
        turn["run_key"]
        for receipt in json.loads(next(out.glob("orders-*-wb-*_report.json")).read_text())[
            "receipts"
        ]
        for turn in receipt["turns"]
        if turn["answered"]
    }
    native_count, reference_count = len(calls["bb"]), len(calls["wb"])
    prompts = []

    def classify(prompt):
        prompts.append(prompt)
        return '{"products":[{"attributes": {"product": "Splunk"}, "name": "Splunk","role":"recommended","source":1,"rank":1}]}'

    monkeypatch.setattr(
        revisions,
        "reextract",
        partial(revisions.reextract, llm_factory=lambda *_: FakeLLM(classify)),
    )
    message = captured(
        commands.answers_reextract,
        path,
        stage=["enumerate"],
        box="wb",
        mention_method="contextual",
        include_successful=True,
        approve_usd=1,
    )
    revision = json.loads(next((out / "extractions").glob("enumerate-wb-*.json")).read_text())
    assert expected
    assert {row["run_key"] for row in revision["results"]} == expected
    assert len(prompts) == len(expected)
    assert all(row["box"] == "wb" and row["mentioned"] is True for row in revision["results"])
    assert all("Reference reply" in p for p in prompts)
    assert "openai reply · extractor " in message
    assert (len(calls["bb"]), len(calls["wb"])) == (native_count, reference_count)


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_branch_receipts_use_context(buyer, monkeypatch, box):  # noqa: F811
    path, out, calls = buyer
    cli("plan", "mentions", path, "--method", "contextual")
    complete = FakeLLM.complete
    extractor_calls = []

    async def classify(self, prompt, **kwargs):
        if '"products"' in prompt:
            extractor_calls.append(prompt)
            # An invalid source must survive export, without inventing a quote.
            result = {
                "products": [
                    {
                        "attributes": {"product": "Splunk"},
                        "name": "Splunk",
                        "role": "recommended",
                        "rank": 1,
                        "source": 99 if len(extractor_calls) == 1 else 1,
                    }
                ]
            }
            return await complete(FakeLLM(lambda _: json.dumps(result)), prompt, **kwargs)
        return await complete(self, prompt, **kwargs)

    monkeypatch.setattr(FakeLLM, "complete", classify)
    store_dialogues(path, box, "scripted")
    report = json.loads(next(out.glob("orders-*_report.json")).read_text())
    turns = [t for r in report["receipts"] for t in r["turns"] if t["answered"]]
    assert len(turns) == len(extractor_calls) == len(calls[box])
    (failed,) = (t for t in turns if t["mention"] is None)
    assert failed["rank"] is None
    assert all(t["mention"] is True and t["rank"] == 1 for t in turns if t is not failed)
    export = json.loads(cli("report", "unresolved", next(out.glob("orders-*/report.json"))))
    assert export["by_reason"] == {"invalid_source_passage": 1}
    (item,) = export["items"]
    assert item["run_key"] == failed["run_key"]
    assert item["source"] == 99
    assert item["quote"] is None
    assert any(t["mention_evidence"] and t["mention_evidence"]["quote"] for t in turns)
    _, study = load_briefs(path)
    paths = storage_paths(study.calibration)
    engine = open_engine(paths.db, read_only=True)
    try:
        with engine.connect() as conn:
            events = list(
                conn.scalars(
                    select(t.events.c.attributes).where(t.events.c.name == f"{box}.extraction")
                )
            )
    finally:
        engine.dispose()
    from brao.storage.blobs import BlobStore

    raw = [
        json.loads(BlobStore.local(paths.blobs).get(row["extraction_response_blob"]))
        for row in events
    ]
    assert any(v["products"][0]["source"] == 99 for v in raw)
    g = graph(next(out.glob("orders-*/funnel.html")))["question_graph"]
    assert sum(n["visibility_counts"]["Mentioned"]["unknown"] for n in g["groups"][0]["nodes"]) == 1
    assert len(extractor_calls) == len(turns)


def test_reextract_reads_selected_scenario_replies_offline(buyer):  # noqa: F811
    path, _out, calls = buyer
    cli("run", "scenarios", path, "--repeats", 1)
    before = len(calls["bb"])
    assert before == 1
    report = cli(
        "answers", "reextract", path, "--stage", "scenarios", "--include-successful", "--dry-run"
    )
    assert f"{before}/{before}" in report
    assert len(calls["bb"]) == before
    with pytest.raises(ConfigError, match="no frozen buyer collection"):
        captured(commands.answers_reextract, path, stage=["scenarios"], box="wb", dry_run=True)


def test_changed_contextual_target_is_refused_on_resume(buyer):  # noqa: F811
    path, _, _ = buyer
    cli("plan", "mentions", path, "--method", "contextual")
    _, study = load_briefs(path)
    design = {**study.mention_target.design, "mention_protocol_sha256": "f" * 64}
    bind_check_plan(study, "brief-control", {"briefs": {}, **design}, save=True)
    with pytest.raises(ConfigError, match="contextual mention"):
        load_briefs(path)


@pytest.mark.parametrize("version", [2, 3, 4, 5])
def test_frozen_product_validation_keeps_its_protocol(buyer, version):  # noqa: F811
    path, _, _ = buyer
    cli("plan", "mentions", path, "--method", "contextual")
    _, study = load_briefs(path)
    old = replace(
        study.mention_target,
        whole_list=version == 2,
        product_ids=version >= 4,
        strict_sources=version >= 5,
        partial_rivals=False,
    )
    bind_check_plan(study, "saved-stage", {"briefs": {}, **old.design}, save=True)
    _, resumed = load_briefs(path)
    assert resumed.mention_target.product_version == version
    assert not resumed.mention_target.legacy
    assert resumed.mention_design == old.design != study.mention_design
    assert resumed.product_matcher().legacy_groups == (version < 5)
    assert not study.product_matcher().legacy_groups


@pytest.mark.parametrize("version", [2, 3])
def test_resume_preserves_frozen_alias_matching(buyer, version):  # noqa: F811
    path, _, _ = buyer
    _, study = load_briefs(path)
    assert study.mention_design == alias_design(4)
    assert study.extraction_template().count(RECOMMENDATION_RULE) == 1
    assert study.extraction_template("role template").count(RECOMMENDATION_RULE) == 1
    bind_check_plan(study, "saved-stage", {"briefs": {}, **alias_design(version)}, save=True)
    _, resumed = load_briefs(path)
    assert resumed.mention_design == alias_design(version)
    assert resumed.extraction_template() == study.extractor_prompt
    assert resumed.extraction_template("role template") == "role template"
    assert resumed.product_matcher().legacy_groups == (version < 3)
    assert not resumed.product_matcher().legacy_aliases


@pytest.mark.parametrize("method", ["contextual", "aliases"])
def test_revision_uses_current_recommendations_without_upgrading_saved_plan(
    buyer,  # noqa: F811
    monkeypatch,
    method,
):
    path, out, _ = buyer
    if method == "contextual":
        cli("plan", "mentions", path, "--method", method)
    _, current = load_briefs(path)
    previous = (
        replace(current.mention_target, previous_roles=True).design
        if current.mention_target
        else alias_design(3)
    )
    bind_check_plan(current, "saved-stage", {"mention_protocol": previous}, save=True)
    prompts = []

    def black(provider):
        return FakeBlackBox(
            "openai",
            lambda _: "If you have the license, pilot Splunk.",
            model=provider.model,
            item=provider.model,
        )

    def classify(prompt):
        prompts.append(prompt)
        role = "recommended" if RECOMMENDATION_RULE in prompt else "mentioned"
        if method == "aliases":
            return json.dumps({"vendors": [{"name": "Splunk", "outcome": role}]})
        product = {
            "attributes": {"product": "Splunk"},
            "name": "Splunk",
            "role": role,
            "source": 1,
            "rank": int(role == "recommended"),
        }
        return json.dumps({"products": [product]})

    def llm(*args):
        return FakeLLM(classify)

    monkeypatch.setattr(
        brief_control,
        "run_blackbox",
        partial(brief_control.run_blackbox, runner_factory=black, llm_factory=llm),
    )
    monkeypatch.setattr(revisions, "reextract", partial(revisions.reextract, llm_factory=llm))
    cli("check", "control", path)
    original = (out / "control_report.json").read_bytes()
    assert prompts
    assert all(RECOMMENDATION_RULE not in text for text in prompts)
    prompts.clear()
    cli(
        "answers",
        "reextract",
        path,
        "--stage",
        "control",
        "--include-successful",
        "--approve-usd",
        "1",
    )
    (file,) = (out / "extractions").glob("*.json")
    revision = json.loads(file.read_text())
    assert prompts
    assert all(text.count(RECOMMENDATION_RULE) == 1 for text in prompts)
    assert all(row["recommended"] is True for row in revision["results"])
    assert (
        revision["definition"]["mention_protocol_sha256"]
        == current.mention_design["mention_protocol_sha256"]
    )
    assert (out / "control_report.json").read_bytes() == original
    assert load_briefs(path)[1].mention_design == previous


@pytest.mark.parametrize("method", ["contextual", "aliases"])
def test_native_import_tracks_active_labels_and_rejects_mixed_protocols(buyer, method):  # noqa: F811
    path, _, _ = buyer
    if method == "contextual":
        cli("plan", "mentions", path, "--method", method)
    _, current = load_briefs(path)
    old = (
        replace(current.mention_target, previous_roles=True).design
        if current.mention_target
        else alias_design(3)
    )
    assert old != current.mention_design
    portable = graph_snapshot("agreement", "Company", [], {}, [], 90, {}.get, **old)
    portable["agreement"] = {"scenarios": {}}
    unversioned = {k: v for k, v in portable.items() if k != "mention_protocol_sha256"}
    with pytest.raises(ConfigError, match="original study ledger"):
        load_briefs(path, native_report=unversioned)
    for seed in [
        {"design": old},
        {"design": current.mention_design, "extraction_revision": old},
        portable,
    ]:
        _, imported = load_briefs(path, native_report=seed)
        assert imported.mention_design == old
        if imported.mention_target:
            assert "unresolved condition" in imported.mention_target.instruction
            assert RECOMMENDATION_RULE not in imported.mention_target.instruction
    bind_check_plan(current, "saved-stage", {"mention_protocol": old}, save=True)
    _, resumed = load_briefs(path)
    assert resumed.mention_design == old
    _, same_ledger = load_briefs(path, native_report=unversioned)
    assert same_ledger.mention_design == old
    with pytest.raises(ConfigError, match="frozen"):
        load_briefs(path, native_report={"design": current.mention_design})


@pytest.mark.parametrize("box", ["bb", "wb"])
def test_seller_outcomes_survive_an_unsupported_higher_rank_across_reports(
    buyer,  # noqa: F811
    monkeypatch,
    box,
):
    path, archive, calls = buyer
    cfg = YAML().load(path)
    cfg["scenarios"]["named"] = [["opening", "r1"], "r2", "decision"]
    YAML().dump(cfg, path)
    cli("plan", "mentions", path, "--method", "contextual")
    complete = FakeLLM.complete
    requests = []

    async def classify(self, prompt, **kwargs):
        if '"products"' in prompt:
            requests.append(prompt)
            result = {
                "products": [
                    {
                        "attributes": {"product": "Unsupported"},
                        "name": "Unsupported",
                        "role": "recommended",
                        "rank": 1,
                        "source": 1,
                    },
                    {
                        "attributes": {"product": "Splunk"},
                        "name": "Splunk",
                        "role": "recommended",
                        "rank": 2,
                        "source": 1,
                    },
                ]
            }
            return await complete(FakeLLM(lambda _: json.dumps(result)), prompt, **kwargs)
        return await complete(self, prompt, **kwargs)

    monkeypatch.setattr(FakeLLM, "complete", classify)
    for action, folder in (
        (commands.enumerate_scenarios, "enumerate"),
        (commands.run_scenarios, "scenarios"),
    ):
        collect = partial(
            captured, action, path, provider="openai", box=box, repeats=1, buyer_mode="scripted"
        )
        collect(approve_usd=5)
        n = len(requests)
        collect()
        assert len(requests) == n == len(calls[box])
        report = archive.parents[1] / folder / "scripted"
        assert "function productHit(" in (report / "funnel.html").read_text()
        for metric, outcome in (
            ("recommended", "yes"),
            ("mentioned", "yes"),
            ("hits@1", "unknown"),
            ("hits@3", "yes"),
        ):
            query = ("report", "replies", report, "--turn", "final", "--metric", metric)
            total = json.loads(cli(*query))["total"]
            result = json.loads(cli(*query, "--outcome", outcome))
            assert result["total"] == total > 0
            for item in result["items"]:
                row = item.get("reply", item)
                assert row["rank"] is None
                assert row["rank_bounds"] == [1, 2]
                assert row["competitor_issue"] == "no_match"
                trace = row["mention_evidence"]["entities"]
                assert trace[0]["issue"] == "no_match"
                assert trace[1]["attributes"]["product"] == "Splunk"
                assert trace[1]["candidate_ids"] == ["splunk_es"]
                assert trace[1]["quote"]
                assert trace[1]["id"] == "splunk_es"
            if metric == "recommended":
                detail = json.loads(cli("report", "answer", report, row["run_key"]))
                assert detail["mention_evidence"]["entities"] == trace
                assert trace[1]["quote"] in detail["text"]
                assert "Entity evidence" in (report / "funnel.html").read_text()
                export = json.loads(cli("report", "unresolved", report))
                assert export["total"] == len(export["items"]) > 0
                assert export["replies_without_entity_evidence"] == 0
                assert export["by_reason"] == {"no_match": export["total"]}
                assert len({i["run_key"] for i in export["items"]}) == export["total"]
                hit = next(i for i in export["items"] if i["run_key"] == row["run_key"])
                assert hit["quote"] == trace[0]["quote"]
                assert hit["attributes"] == {"product": "Unsupported"}
                assert hit["candidate_ids"] == []
                assert hit["turn"] >= 1


@pytest.mark.parametrize("nested", [False, True])
def test_resume_preserves_frozen_grader_including_imported_graybox(buyer, nested):  # noqa: F811
    path, _, _ = buyer
    cli("plan", "mentions", path, "--method", "contextual")
    _, study = load_briefs(path)
    current = study.mention_target
    assert not current.legacy
    legacy = replace(current, legacy=True)
    plan = {"mention_protocol": legacy.design} if nested else {"briefs": {}, **legacy.design}
    bind_check_plan(study, "saved-stage", plan, save=True)
    _, resumed = load_briefs(path)
    assert resumed.mention_target.legacy
    assert resumed.mention_design == legacy.design
    assert resumed.mention_design != current.design
    assert not resumed.product_matcher().exact_names
    bind_check_plan(resumed, "mixed", {"briefs": {}, **current.design}, save=True)
    with pytest.raises(ConfigError, match="contextual mention"):
        load_briefs(path)


def test_alias_implication_does_not_change_frozen_closings(buyer):  # noqa: F811
    path, _, _ = buyer
    cfg, study = load_briefs(path)
    assert mentioned("Try it.", cfg.company, study.product_matcher(), None, None, recommended=True)
    bind_check_plan(study, "saved", {"briefs": {}, "mention_method": "aliases"}, save=True)
    _, resumed = load_briefs(path)
    assert resumed.mention_design == {"mention_method": "aliases"}
    assert not mentioned(
        "Try it.", cfg.company, resumed.product_matcher(), None, None, recommended=True
    )


def test_recovery_from_failed_extraction_can_supply_partial_rivals(buyer, monkeypatch):  # noqa: F811
    path, _, _ = buyer
    cli("plan", "mentions", path, "--method", "contextual")
    cfg, study = load_briefs(path)
    monkeypatch.setattr(type(study), "vendor_role_template", lambda *_: "extract roles")
    spec = RunSpec(cfg.name, "buyer", "siem", "openai", "bb", "h", study.intents[0].id, 0, 0)
    original = Reply(SimpleNamespace(answer_blob="saved"), "Try Splunk and Elastic Security.", None)
    response = {
        "products": [
            {
                "attributes": {"product": "Splunk"},
                "name": "Splunk",
                "role": "recommended",
                "rank": 1,
                "source": 1,
            },
            {
                "attributes": {"product": "Elastic Security"},
                "name": "Elastic Security",
                "role": "recommended",
                "rank": 2,
                "source": 1,
            },
            {
                "attributes": {"product": "Unsupported"},
                "name": "Unsupported",
                "role": "recommended",
                "rank": 3,
                "source": 1,
            },
        ]
    }
    retry = Reply(SimpleNamespace(extraction="partial"), json.dumps(response), None)
    restored, _ = asyncio.run(
        recover_saved_extraction(
            study,
            None,
            SimpleNamespace(spec=spec),
            original,
            lambda _: retry,
            lambda: 0,
            phase="buyer",
            collect=False,
        )
    )
    evidence = restored.for_routing(cfg.company, study.product_matcher(), study)
    assert evidence.vendors is None
    assert [r["name"] for r in evidence.partial_rivals.confirmed] == ["Elastic Security"]


def test_mention_recovery_cannot_graft_a_new_recommendation_onto_empty_ranks(buyer):  # noqa: F811
    path, _, _ = buyer
    cli("plan", "mentions", path, "--method", "contextual")
    cfg, study = load_briefs(path)
    spec = RunSpec(cfg.name, "buyer", "siem", "openai", "bb", "h", study.intents[0].id, 0, 0)
    original = Reply(
        SimpleNamespace(answer_blob="saved"),
        "Try Splunk.",
        (),
        mention_evidence={"role": "unclear", "quote": ""},
    )
    role = {
        "attributes": {"product": "Splunk"},
        "name": "Splunk",
        "role": "recommended",
        "rank": 1,
        "source": 1,
    }
    retry = Reply(SimpleNamespace(status="done"), json.dumps({"products": [role]}), (cfg.company,))
    restored, _ = asyncio.run(
        recover_saved_extraction(
            study,
            None,
            SimpleNamespace(spec=spec),
            original,
            lambda _: retry,
            lambda: 0,
            phase="buyer",
            collect=False,
        )
    )
    assert restored.ids == ()
    assert restored.mention_evidence["role"] == "unclear"
    assert (
        restored.for_routing(cfg.company, study.product_matcher(), study).company_mentioned is None
    )


def test_export_all_entity_issues_and_page_by_extraction_row(buyer, monkeypatch):  # noqa: F811
    path, archive, calls = buyer
    registry = path.parent.parent / "panel/entities.yml"
    data = YAML().load(registry)
    for key in ["splunk_es", "elastic_security"]:
        data["entities"][key]["product"].append("Shared")
    YAML().dump(data, registry)
    cfg = YAML().load(path)
    cfg["scenarios"]["named"] = [["opening", "r1"], "r2", "decision"]
    YAML().dump(cfg, path)
    cli("plan", "mentions", path, "--method", "contextual")
    complete = FakeLLM.complete

    async def classify(self, prompt, **kwargs):
        if '"products"' in prompt:
            claims = [
                {
                    "name": value or "Unknown",
                    "attributes": {"product": value},
                    "role": "mentioned",
                    "rank": 0,
                    "source": 1,
                }
                for value in ("Shared", "Unregistered", None)
            ]
            return await complete(
                FakeLLM(lambda _: json.dumps({"products": claims})), prompt, **kwargs
            )
        return await complete(self, prompt, **kwargs)

    monkeypatch.setattr(FakeLLM, "complete", classify)
    cli(
        "run",
        "scenarios",
        path,
        "--provider",
        "openai",
        "--scenario",
        "named",
        "--buyer-mode",
        "scripted",
        "--repeats",
        "1",
        "--approve-usd",
        "5",
    )
    report = archive.parents[1] / "scenarios/scripted"
    assert json.loads(cli("report", "overview", report))["mention_method"] == "contextual"
    command = ("report", "unresolved", report)
    output = json.loads(cli(*command))
    n = len(calls["bb"])
    assert n > 0
    assert output["replies"] == n
    assert output["total"] == 3 * n
    assert output["by_reason"] == {"ambiguous_match": n, "no_match": n, "missing_attributes": n}
    first = output["items"][0]
    assert first["candidate_ids"] == ["elastic_security", "splunk_es"]
    assert first["dialogue_id"] == 0
    assert first["quote"] in json.loads(cli("report", "answer", report, first["run_key"]))["text"]
    assert json.loads(cli(*command, "--limit", "1"))["next_offset"] == 1
    assert json.loads(cli(*command, "--offset", "1"))["items"] == output["items"][1:]
    assert output["next_offset"] is None
