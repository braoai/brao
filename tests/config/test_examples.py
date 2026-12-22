"""All example configs validate; warnings are exactly the expected placeholders and artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from markdown_it import MarkdownIt
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema
from ruamel.yaml import YAML

from brao.config import ConfigKind, Severity, validate_path
from brao.config.base import sqlite_path
from brao.config.briefs import BriefStudy
from brao.config.check import CheckConfig
from tests.conftest import EXAMPLES, REPO_ROOT

# Paths relative to tests/fixtures/panel; pricing.yaml is shared by the test studies.
EXAMPLE_KINDS = {
    "panel.yml": ConfigKind.PANEL,
    "providers.yml": ConfigKind.PROVIDERS,
    "page-check.yaml": ConfigKind.CHECK,
    "governance.yaml": ConfigKind.GOVERNANCE,
    "entities.yml": ConfigKind.ENTITIES,
    "requirements.yaml": ConfigKind.REQUIREMENTS,
    "../pricing.yaml": ConfigKind.PRICING,
}

# Placeholders the kit leaves for the user (KICKOFF.md): (file, loc).
EXPECTED_PLACEHOLDERS = {
    ("page-check.yaml", "check.name"),
    ("page-check.yaml", "target.vendor"),
    ("page-check.yaml", "target.url"),
}


@pytest.mark.parametrize(("name", "kind"), EXAMPLE_KINDS.items())
def test_example_validates(name: str, kind: ConfigKind) -> None:
    report = validate_path(EXAMPLES / name)
    assert report.errors == []
    assert report.kind is kind


def test_published_buyer_yaml_schema_matches_the_validation_model() -> None:
    assets = REPO_ROOT / "skills/brao-study/assets"
    published = json.loads((assets / "study.schema.json").read_text(encoding="utf-8"))
    assert published == {
        "$schema": GenerateJsonSchema.schema_dialect,
        **BriefStudy.model_json_schema(mode="validation"),
    }


def test_skill_starter_validates_with_its_referenced_inputs() -> None:
    example = REPO_ROOT / "skills/brao-study/assets/study.yml"
    report = validate_path(example)
    assert report.kind is ConfigKind.STUDY
    assert report.errors == []
    assert report.warnings == []
    study = report.files[report.path].model
    assert isinstance(study, BriefStudy)
    assert study.company == "room_bar_pro"
    assert study.control == "full_brief"
    assert "Microsoft Teams" in study.context(study.control)
    assert not validate_path(example.with_name("survey-study.yml")).failed(strict=True)


def test_study_skill_navigation_reaches_every_guide_and_section() -> None:
    root = REPO_ROOT / "skills/brao-study"
    entry = root / "SKILL.md"
    guides = set((root / "references").glob("*.md"))
    # Parse tables too. The task map lives in a table and examples can contain fake headings.
    parser = MarkdownIt().enable("table")
    docs = {path: parser.parse(path.read_text()) for path in [entry, *guides]}
    headings = {
        path: {
            re.sub(r"[^\w -]", "", tokens[i + 1].content.lower()).replace(" ", "-")
            for i, token in enumerate(tokens)
            if token.type == "heading_open"
        }
        for path, tokens in docs.items()
    }
    linked = set()
    for path, tokens in docs.items():
        for token in tokens:
            for link in token.children or []:
                if link.type != "link_open":
                    continue
                href = str(link.attrGet("href"))
                if href.startswith(("http://", "https://", "mailto:")):
                    continue
                name, _, anchor = href.partition("#")
                target = (path.parent / name).resolve() if name else path
                assert target.is_file(), (path, href)
                if anchor and target in docs:
                    assert anchor in headings[target], (path, href)
                if path == entry:
                    linked.add(target)
    assert guides <= linked


def test_scripted_buyer_mode_round_trips_as_configured() -> None:
    report = validate_path(REPO_ROOT / "skills/brao-study/assets/study.yml")
    data = report.files[report.path].doc.data
    scripted = BriefStudy.model_validate({**data, "buyer_mode": "scripted"})
    assert scripted.buyer_mode == "scripted"
    assert scripted.model_dump()["buyer_mode"] == "scripted"
    assert BriefStudy.model_validate(scripted.model_dump()).buyer_mode == scripted.buyer_mode
    with pytest.raises(ValidationError, match="buyer_mode"):
        BriefStudy.model_validate({**data, "buyer_mode": "blind"})


def test_check_bundle_loads_every_referenced_file() -> None:
    report = validate_path(EXAMPLES / "page-check.yaml")
    loaded = {path.relative_to(EXAMPLES.parent).as_posix() for path in report.files}
    assert loaded == {
        (Path("panel") / name).as_posix().replace("panel/../", "") for name in EXAMPLE_KINDS
    }


def test_check_bundle_warnings_are_placeholders_and_missing_artifacts() -> None:
    report = validate_path(EXAMPLES / "page-check.yaml")
    placeholders = {
        (issue.file.relative_to(EXAMPLES).as_posix(), issue.loc)
        for issue in report.warnings
        if issue.code == "placeholder" and issue.file is not None
    }
    assert placeholders == EXPECTED_PLACEHOLDERS
    others = {(i.code, i.loc) for i in report.warnings if i.code != "placeholder"}
    assert not others
    assert [(i.code, i.loc) for i in report.infos] == [
        ("skipped", "target.vendor"),
    ]


def test_issue_positions_point_at_the_value() -> None:
    report = validate_path(EXAMPLES / "page-check.yaml")
    issue = next(i for i in report.warnings if i.loc == "target.url")
    line = (EXAMPLES / "page-check.yaml").read_text().splitlines()[issue.line - 1]
    assert line[issue.col - 1 :].startswith("https://<vendor-domain>/pricing")
    expected = f"tests/fixtures/panel/page-check.yaml:{issue.line}:{issue.col}: warning:"
    assert issue.format(cwd=REPO_ROOT).startswith(expected)


def test_governance_regexes_are_not_scanned_for_placeholders() -> None:
    report = validate_path(EXAMPLES / "governance.yaml")
    assert [i for i in report.issues if i.severity is not Severity.INFO] == []


def test_validation_does_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kit: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert validate_path(EXAMPLES / "page-check.yaml").errors == []
    assert validate_path(kit / "page-check.yaml").errors == []  # a copy elsewhere works too


def test_references_resolve_relative_to_the_config_file() -> None:
    report = validate_path(EXAMPLES / "page-check.yaml")
    (check,) = report.configs(ConfigKind.CHECK)
    assert isinstance(check.model, CheckConfig)
    assert check.model.facts is None
    # one database for the whole study, two levels above the panel
    assert (
        check.resolve(sqlite_path(check.model.storage.url))
        == EXAMPLES.parents[1] / "runs" / "brao.db"
    )
    (panel,) = report.configs(ConfigKind.PANEL)
    assert panel.resolve(panel.model.provider_config) == EXAMPLES / "providers.yml"


def test_report_cutoffs_are_ordered_distinct_positive_integers():
    from pydantic import ValidationError

    from brao.config.calibration import CalibrationReport

    assert CalibrationReport(out="reports").hits_at == [1, 3]
    for cutoffs in ([], [5, 1, 3]):
        assert (
            CalibrationReport.model_validate({"out": "reports", "hits_at": cutoffs}).hits_at
            == cutoffs
        )
    for invalid in ([0], [-1], [1, 1], [True], [1.5], ["3"]):
        with pytest.raises(ValidationError):
            CalibrationReport.model_validate({"out": "reports", "hits_at": invalid})


def test_smartsheet_study_and_page_test_validate_as_a_unit():
    from brao.config.entities import EntitiesFile
    from brao.vendors.match import VendorMatcher

    root = REPO_ROOT / "examples/smartsheet"
    for filename in ("study.yml", "providers.yml", "ab/ab.yml", "ab/panel.yml", "entities.yml"):
        report = validate_path(root / filename)
        assert not report.failed(strict=True)
    registry = report.files[report.path].model
    assert isinstance(registry, EntitiesFile)
    matcher = VendorMatcher(registry.registry)
    study = validate_path(root / "study.yml")
    cfg = study.files[study.path].model
    assert isinstance(cfg, BriefStudy)
    assert matcher.vendor_id("Smartsheet") == cfg.company == "smartsheet"
    assert matcher.vendor_id("Airtable") != cfg.company
    assert cfg.scenarios.keys() == cfg.scenario_labels.keys()
    for volume in ("tracker_15k", "tracker_40k"):
        assert cfg.assignment(volume) == (
            [["shortlist"], ["workflow"], [volume]],
            "mentioned_choice",
        )
    assert cfg.assignment("desktop_40k") == (
        [["shortlist"], ["desktop_only"], ["tracker_40k"]],
        "mentioned_choice",
    )
    closing = cfg.modules["mentioned_choice"]
    assert closing.conditions.alternatives.groups == {"provider": "other"}
    assert closing.fallback == "open_choice"
    assert {rule.type for rule in cfg.verification_rules.values()} == {"factual", "sources"}


def test_smartsheet_snapshots_share_questions_and_the_original_page_replies():
    import hashlib

    root = REPO_ROOT / "examples/smartsheet"
    cfg = BriefStudy.model_validate(YAML().load(root / "study.yml"))

    def snapshot(name):
        folder = root / "reports" / name
        assert (folder / "funnel.html").is_file()
        return json.loads((folder / "report.json").read_bytes())

    native = snapshot("funnel")
    agreement = snapshot("agreement")
    ab = snapshot("ab")
    assert native["design"]["company"] == cfg.company
    assert native["design"]["buyer_mode"] == cfg.buyer_mode == "scripted"
    # The desktop-only scenario appears in Funnel alone. The paired studies
    # keep the original buyer transcripts, including their conditional closing.
    original = [row for row in native["rows"] if row["scenario"] == "tracker_40k"]
    desktop = [row for row in native["rows"] if row["scenario"] == "desktop_40k"]
    assert len(original) == len(ab["dialogues"]) == 140
    assert len(desktop) == 140
    assert [row["id"] for row in native["rows"]] == list(range(280))
    expected = [cfg.message([key]) for key in ("shortlist", "desktop_only", "tracker_40k")]
    for row in desktop:
        assert [turn["prompt"] for turn in row["turns"][:-1]] == expected
        assert row["end_reason"] == "closing_answer"
        assert row["turns"][-1]["modules"] == ["mentioned_choice"]
    capacity = [row["turns"][2]["hits@1"] for row in desktop]
    assert capacity.count(True) == 119
    assert capacity.count(None) == 1
    for check in native["verification"]["rows"]:
        assert native["rows"][check["dialogue_id"]]["scenario"] == check["scenario"]
    assert (
        agreement["graybox"]["derived_from"]["source_sha256"]
        == hashlib.sha256((root / "reports/ab/report.json").read_bytes()).hexdigest()
    )
    questions = [cfg.message([key]) for key in ("shortlist", "workflow", "tracker_40k")]
    for row, pair, experiment in zip(
        original, agreement["dialogues"], ab["dialogues"], strict=True
    ):
        assert row["scenario"] == pair["scenario"] == experiment["scenario"] == "tracker_40k"
        assert [t["prompt"] for t in row["turns"][:-1]] == questions
        for t, view, arms in zip(row["turns"], pair["turns"], experiment["turns"], strict=True):
            assert t["prompt"] == view["question"] == arms["question"]
            assert t["answer_blob"] == view["boxes"]["blackbox"]["answer_blob"]
            assert view["boxes"]["graybox"]["answer_blob"] == arms["a"]["answer_blob"]
    for replies, expected in [
        ([row["turns"][-1] for row in original], (46, 121)),
        ([row["turns"][-1] for row in desktop], (101, 126)),
        ([pair["turns"][-1]["a"] for pair in ab["dialogues"]], (59, 109)),
        ([pair["turns"][-1]["b"] for pair in ab["dialogues"]], (91, 123)),
    ]:
        assert (
            sum(r["hits@1"] for r in replies),
            sum(r["recommended"] for r in replies),
        ) == expected


@pytest.mark.parametrize("enumeration", [False, True])
def test_validate_comparison_groups_against_the_registry(video_kit, enumeration):
    root = video_kit
    path = root / "study.yml"
    yaml = YAML()
    cfg = yaml.load(path)
    rule = cfg["modules"]["mentioned_options"]
    if enumeration:
        cfg["enumerate"]["competitor_branch"] = rule = {
            "selection": "mentioned",
            "question": "Choose from {options}?",
            "conditions": {"alternatives": {}},
        }
    prefix = "enumerate.competitor_branch" if enumeration else "modules.mentioned_options"
    field = rule["conditions"]["alternatives"]
    field.pop("unknown_groups", None)
    field["groups"] = {"manufacturer": ["poly", "yelink"]}
    yaml.dump(cfg, path)
    (error,) = validate_path(path).errors
    assert error.loc == prefix + ".conditions.alternatives.groups.manufacturer[1]"
    assert "yelink" in error.message
    field["groups"] = {"manufacturer": ["poly", "yealink"]}
    yaml.dump(cfg, path)
    assert not validate_path(path).errors
    registry = root / "entities.yml"
    registry.write_text(registry.read_text().replace("    manufacturer: neat\n", "", 1))
    for value in ("other", "same"):
        field["groups"] = {"manufacturer": value}
        yaml.dump(cfg, path)
        (error,) = validate_path(path).errors
        assert error.file == registry
        assert "entities.neat_bar_2.manufacturer" in error.message


def test_group_alias_validation_and_groups_without_registered_products(video_kit):
    root = video_kit
    path = root / "study.yml"
    registry = root / "entities.yml"
    yaml = YAML()
    cfg = yaml.load(path)
    alternatives = cfg["modules"]["mentioned_options"]["conditions"]["alternatives"]
    alternatives.pop("unknown_groups", None)
    alternatives["groups"] = {"manufacturer": ["other_family"]}
    yaml.dump(cfg, path)
    vendors = yaml.load(registry)
    vendors["dictionaries"]["manufacturer"]["other_family"] = ["New Brand"]
    yaml.dump(vendors, registry)
    assert validate_path(registry).kind == ConfigKind.ENTITIES
    assert not validate_path(path).errors
    vendors["dictionaries"]["manufacturer"]["different"] = ["New-Brand", "++"]
    yaml.dump(vendors, registry)
    errors = validate_path(registry).errors
    assert "invalid alias" in errors[0].message


def test_study_roles_are_explicit_and_only_assistants_are_measured(kit: Path) -> None:
    from brao.calibration.brief_study import load_briefs
    from brao.config.calibration import extractor_provider, verifier_provider

    path = kit.parent / "analytics/study.yml"
    yaml = YAML()
    config = yaml.load(path)
    config["models"][0]["verifier"] = "gemini/gemini-3.8-flash"
    yaml.dump(config, path)
    cfg, study = load_briefs(path, routing_templates=True)
    assert cfg.providers == ["openai"]
    assert study.cal.provider("google") is None
    assert study.cal.provider("anthropic") is None
    assert study.cal.endpoint(cfg.roles("openai").buyer).api_key_env == "GEMINI_API_KEY"
    assert extractor_provider(study.cal, "openai").model == "anthropic/claude-sonnet-5-5"
    assert verifier_provider(study.cal, "openai").model == "gemini/gemini-3.8-flash"


def test_reject_ambiguous_or_incomplete_roles() -> None:
    data = YAML().load(REPO_ROOT / "examples/smartsheet/study.yml")
    (claude,) = data["models"]
    with pytest.raises(ValidationError, match="only one measured assistant"):
        BriefStudy.model_validate({**data, "models": [claude, claude]})
    with pytest.raises(ValidationError, match="different provider"):
        BriefStudy.model_validate(
            {**data, "models": [{**claude, "extractor": claude["assistant"]}]}
        )
    for role in ("assistant", "buyer", "extractor", "verifier"):
        model = {k: v for k, v in claude.items() if k != role}
        with pytest.raises(ValidationError, match=role):
            BriefStudy.model_validate({**data, "models": [model]})
    with pytest.raises(ValidationError, match="providers"):
        BriefStudy.model_validate({**data, "providers": ["anthropic"]})


def test_only_measured_assistants_require_search_settings(kit: Path) -> None:
    path = kit.parent / "analytics/study.yml"
    yaml = YAML()
    settings = yaml.load(kit / "providers.yml")
    for profile in settings["providers"]:
        if profile["name"] == "anthropic":
            profile.pop("blackbox")
            profile.pop("whitebox")
    yaml.dump(settings, kit / "providers.yml")
    assert not validate_path(path).errors
    data = yaml.load(path)
    model = data["models"][0]
    model["assistant"], model["extractor"] = model["extractor"], model["assistant"]
    yaml.dump(data, path)
    assert any("blackbox options" in issue.message for issue in validate_path(path).errors)


def test_smartsheet_example_requires_only_native_search() -> None:
    from brao.calibration.brief_study import load_briefs

    path = REPO_ROOT / "examples/smartsheet/study.yml"
    cfg, study = load_briefs(path, routing_templates=True)
    assert cfg.providers == ["anthropic"]
    provider = study.cal.provider("anthropic")
    assert provider.blackbox.web_search == "native"
    assert provider.whitebox is None
    assert not study.cal.search_engines
    assert "brave" not in study.cal.model_summary("anthropic")
    assert not validate_path(path).failed(strict=True)


@pytest.mark.parametrize(
    "filename",
    [
        "examples/smartsheet/study.yml",
        "skills/brao-study/assets/study.yml",
        "skills/brao-study/assets/survey-study.yml",
    ],
)
def test_starters_use_openai_only_for_analysis(filename: str) -> None:
    from brao.calibration.brief_study import load_briefs

    cfg, study = load_briefs(REPO_ROOT / filename, routing_templates=True)
    assert cfg.providers == ["anthropic"]
    roles = cfg.roles("anthropic")
    assert roles.buyer == roles.assistant == "anthropic/claude-sonnet-5-5"
    assert roles.extractor == roles.verifier == "openai/gpt-6-luna"
    assert study.cal.endpoint(roles.extractor).api_key_env == "OPENAI_API_KEY"
    assert study.pricing.entry("llm", roles.extractor) is not None
