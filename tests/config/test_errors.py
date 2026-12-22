"""Broken configs give readable, positioned errors (and never echo secrets)."""

from __future__ import annotations

from pathlib import Path

import pytest

from brao.cli import main
from brao.config import ConfigIssue, validate_path

# Built at runtime so the repository never contains a string shaped like a real credential.
FAKE_KEY = "sk-" + "ant-api03-" + "Q7w" * 15
# A value that redact() would NOT hide by pattern: tests with it prove the value is never printed.
PLAIN_VALUE = "zebra-umbrella-0042"


def mutate(kit: Path, name: str, old: str, new: str, *, first_only: bool = False) -> Path:
    path = kit / name
    text = path.read_text()
    count = text.count(old)
    assert count == 1 or (first_only and count > 1), f"{old!r} occurs {count} times in {name}"
    path.write_text(text.replace(old, new, 1))
    return path


def line_of(path: Path, needle: str) -> int:
    lines = path.read_text().splitlines()
    return next(i for i, line in enumerate(lines, 1) if needle in line)


def only_error(issues: list[ConfigIssue], **expected: object) -> ConfigIssue:
    matches = [i for i in issues if all(getattr(i, k) == v for k, v in expected.items())]
    assert len(matches) == 1, [i.format() for i in issues]
    return matches[0]


def errors_of(kit: Path, name: str = "page-check.yaml") -> list[ConfigIssue]:
    return validate_path(kit / name).errors


def test_unknown_key_suggests_the_right_one(kit: Path) -> None:
    path = mutate(kit, "page-check.yaml", "measurement:", "measurment:")
    errors = errors_of(kit)
    typo = only_error(errors, code="unknown-key")
    assert typo.loc == "measurment"
    assert "did you mean 'measurement'?" in typo.message
    assert typo.line == line_of(path, "measurment:")
    missing = only_error(errors, code="missing-key")
    assert missing.loc == "measurement"


def test_missing_referenced_file(kit: Path) -> None:
    path = mutate(kit, "panel.yml", "entities: ./entities.yml", "entities: ./missing.yaml")
    error = only_error(errors_of(kit, "panel.yml"), code="missing-file")
    assert error.loc == "category.entities"
    assert error.line == line_of(path, "entities: ./missing.yaml")
    assert "missing.yaml" in error.message


def test_wrong_type(kit: Path) -> None:
    path = mutate(kit, "providers.yml", "results_k: 10", "results_k: ten", first_only=True)
    error = only_error(errors_of(kit, "providers.yml"))
    assert error.loc == "providers[0].whitebox.results_k"
    assert "valid integer" in error.message
    assert error.line == line_of(path, "results_k: ten")


def test_direct_tool_execution_is_anthropic_only() -> None:
    from pydantic import ValidationError

    from brao.config.calibration import Provider

    with pytest.raises(ValidationError, match="direct is only supported for Anthropic"):
        Provider.model_validate(
            {
                "name": "openai",
                "model": "openai/test",
                "api_key_env": "TEST_KEY",
                "reasoning": "medium",
                "blackbox": {"web_search": "native", "tool_execution": "direct"},
            }
        )


def test_missing_whitebox_prompt_override(kit: Path) -> None:
    mutate(kit, "providers.yml", "search: brave", "search: brave\n      system_prompt: missing.md")
    error = only_error(errors_of(kit, "providers.yml"), code="missing-file")
    assert error.loc == "providers[0].whitebox.system_prompt"


def test_measured_provider_must_be_configured(kit: Path) -> None:
    from ruamel.yaml import YAML

    yaml = YAML()
    config = yaml.load(kit / "panel.yml")
    config["models"].pop()
    yaml.dump(config, kit / "panel.yml")
    errors = errors_of(kit)
    assert {e.loc for e in errors} == {"measurement.providers[1]", "experiment.providers[1]"}
    for error in errors:
        assert error.code == "unknown-ref"
        assert error.file == kit / "page-check.yaml"
        assert "'openai' is not configured" in error.message


def test_target_vendor_must_be_in_the_registry(kit: Path) -> None:
    mutate(kit, "page-check.yaml", "vendor: <vendor_id>", "vendor: splunk")
    error = only_error(errors_of(kit), code="unknown-ref")
    assert error.loc == "target.vendor"
    assert "'splunk' is not in entities.yml (did you mean 'splunk_es'?)" in error.message


def test_invalid_regex_in_governance(kit: Path) -> None:
    path = mutate(kit, "governance.yaml", r"- '\btrusted by\b'", "- '(trusted by'")
    error = only_error(errors_of(kit, "governance.yaml"))
    assert error.loc == "needs_fact.social_proof[1]"
    assert "invalid regular expression" in error.message
    assert error.line == line_of(path, "(trusted by")


@pytest.mark.parametrize(
    ("name", "old", "new", "loc", "message"),
    [
        ("panel.yml", "telemetry: false", "telemetry: true", "telemetry", "always off"),
        (
            "governance.yaml",
            "cloaking: forbidden",
            "cloaking: allowed",
            "cloaking",
            "GOVERNANCE §6",
        ),
        (
            "panel.yml",
            "split: train}",
            "split: holdout}",
            "design.pilot.split",
            "never reads holdout",
        ),
        (
            "panel.yml",
            "assistant: openai/gpt-6.1-sol",
            "assistant: gemini/gemini-3.8-flash",
            "models[1].assistant",
            "use a model ID",
        ),
        ("panel.yml", "holdout: 0.4}", "holdout: 0.5}", "intents.split", "must equal 1"),
        ("panel.yml", "  n: 60", "  n: 6", "design.pilot.intents", "train cases"),
    ],
)
def test_rule_violations(kit: Path, name: str, old: str, new: str, loc: str, message: str) -> None:
    mutate(kit, name, old, new)
    error = only_error(errors_of(kit, name))
    assert error.loc == loc
    assert message in error.message


def test_duplicate_yaml_key_reports_the_key_only(kit: Path) -> None:
    path = mutate(kit, "page-check.yaml", "  seed: 7\n", f"  seed: 7\n  seed: {FAKE_KEY}\n")
    error = only_error(errors_of(kit), code="duplicate-key")
    assert error.message == "duplicate key 'seed'"
    assert error.line == line_of(path, FAKE_KEY)


def test_credential_shaped_value_is_an_error(kit: Path) -> None:
    mutate(kit, "providers.yml", "api_key_env: ANTHROPIC_API_KEY", f"api_key_env: {FAKE_KEY}")
    errors = errors_of(kit, "providers.yml")
    assert only_error(errors, code="secret").loc == "providers[0].api_key_env"
    assert any(
        i.code == "invalid" and "NAME of an environment variable" in i.message for i in errors
    )


def test_invalid_values_are_never_echoed(kit: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mutate(kit, "providers.yml", "api_key_env: ANTHROPIC_API_KEY", f"api_key_env: {PLAIN_VALUE}")
    errors = errors_of(kit, "providers.yml")
    assert errors
    assert all(PLAIN_VALUE not in issue.message for issue in errors)
    assert main(["validate", str(kit / "providers.yml")]) == 2
    captured = capsys.readouterr()
    assert PLAIN_VALUE not in captured.out + captured.err


def test_secret_named_key_is_rejected(kit: Path) -> None:
    mutate(kit, "page-check.yaml", "  seed: 7\n", "  seed: 7\n  api_key: hunter2-not-a-real-key\n")
    errors = errors_of(kit)
    assert only_error(errors, code="secret").loc == "check.api_key"
    assert only_error(errors, code="unknown-key").loc == "check.api_key"


def test_yaml_syntax_error_does_not_echo_the_source_line(
    kit: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = kit / "page-check.yaml"
    path.write_text(path.read_text() + f"broken: [{PLAIN_VALUE}\n")
    error = only_error(errors_of(kit), code="yaml-syntax")
    assert error.line is not None
    assert PLAIN_VALUE not in error.message
    assert main(["validate", str(path)]) == 2
    captured = capsys.readouterr()
    assert PLAIN_VALUE not in captured.out + captured.err


@pytest.fixture
def evidence_kit(kit: Path) -> Path:
    with (kit / "page-check.yaml").open("a") as stream:
        stream.write("\nfacts: {sheet: ./evidence.yaml}\n")
    (kit / "evidence.yaml").write_text("""vendor: splunk_es
status: draft
confirmed_by: null
confirmed_at: null
facts:
  - id: attestation
    requirement: soc2_type2
    meets: true
    statement: Holds an attestation.
    evidence_url: https://example.com/evidence
""")
    return kit


def test_confirmed_fact_sheet_needs_confirmer_and_time(evidence_kit: Path) -> None:
    name = "evidence.yaml"
    mutate(evidence_kit, name, "status: draft", "status: confirmed")
    error = only_error(errors_of(evidence_kit, name))
    assert "confirmed_by is required" in error.message
    assert "confirmed_at is required" in error.message


@pytest.mark.parametrize(
    ("timestamp", "ok"), [("2026-11-08T10:00:00Z", True), ("2026-11-08T10:00:00", False)]
)
def test_confirmed_at_needs_a_time_zone(evidence_kit: Path, timestamp: str, ok: bool) -> None:
    name = "evidence.yaml"
    mutate(evidence_kit, name, "status: draft", "status: confirmed")
    mutate(evidence_kit, name, "confirmed_by: null", "confirmed_by: Jane Doe")
    mutate(evidence_kit, name, "confirmed_at: null", f"confirmed_at: {timestamp}")
    errors = errors_of(evidence_kit, name)
    assert (errors == []) is ok, [i.format() for i in errors]


def test_fact_requirement_must_exist(evidence_kit: Path) -> None:
    mutate(evidence_kit, "evidence.yaml", "requirement: soc2_type2", "requirement: soc2")
    error = only_error(errors_of(evidence_kit), code="unknown-ref")
    assert error.file == evidence_kit / "evidence.yaml"
    assert error.loc == "facts[0].requirement"


def test_duplicate_vendor_id(kit: Path) -> None:
    path = kit / "entities.yml"
    path.write_text(
        path.read_text() + "\n  wazuh:\n    product: Wazuh Cloud\n    domains: [wazuh.example]\n"
    )
    error = only_error(errors_of(kit, "entities.yml"))
    assert "duplicate" in error.message.lower()


def test_alias_clash_between_vendors(kit: Path) -> None:
    mutate(
        kit,
        "entities.yml",
        'product: ["SentinelOne Singularity Platform", "SentinelOne", "SentinelOne Singularity"',
        'product: ["SentinelOne Singularity Platform", "Sentinel", "SentinelOne Singularity"',
    )
    # Field aliases can overlap. A row matching both must remain unresolved.
    assert not errors_of(kit, "entities.yml")


def test_filter_with_unknown_requirement(kit: Path) -> None:
    mutate(kit, "page-check.yaml", "filter: null", "filter: {requirements: [eu_residence]}")
    error = only_error(errors_of(kit))
    assert error.loc == "cases.filter.requirements[0]"
    assert "did you mean 'eu_residency'?" in error.message


def test_removed_generation_settings_are_rejected(kit: Path) -> None:
    mutate(kit, "panel.yml", "intents:", "intents:\n  generator: {}", first_only=True)
    assert only_error(errors_of(kit, "panel.yml")).loc == "intents.generator"


def test_unknown_config_kind(tmp_path: Path) -> None:
    path = tmp_path / "mystery.yaml"
    path.write_text("hello: world\n")
    error = only_error(validate_path(path).errors)
    assert error.code == "kind"
    assert "--kind" in error.message


def test_cli_prints_file_line_and_column(kit: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = mutate(kit, "page-check.yaml", "measurement:", "measurment:")
    assert main(["validate", str(path)]) == 2
    out = capsys.readouterr().out
    assert (
        f"page-check.yaml:{line_of(path, 'measurment:')}:1: error: measurment: unknown key" in out
    )


def test_referenced_configs_are_checked_even_when_the_root_is_broken(kit: Path) -> None:
    mutate(kit, "page-check.yaml", "measurement:", "measurment:")
    mutate(kit, "governance.yaml", "cloaking: forbidden", "cloaking: allowed")
    mutate(kit, "panel.yml", "split: train}", "split: holdout}")
    errors = errors_of(kit)
    assert only_error(errors, loc="cloaking").file == kit / "governance.yaml"
    assert only_error(errors, loc="design.pilot.split").file == kit / "panel.yml"
    assert only_error(errors, code="unknown-key").loc == "measurment"


# --- review regressions: crash safety, broken non-root configs, readable typos, hard rules -----


@pytest.mark.parametrize(
    ("name", "old", "new", "code"),
    [
        (
            "evidence.yaml",
            "confirmed_at: null",
            "confirmed_at: 2026-02-30T10:00:00Z",
            "yaml-value",
        ),
        ("page-check.yaml", "  seed: 7\n", "  seed: !!int abc\n", "yaml-value"),
        ("page-check.yaml", "  seed: 7\n", "  seed: 7\nloop: &a [*a]\n", "yaml-syntax"),
        (
            "panel.yml",
            "entities: ./entities.yml",
            "entities: ~nosuchuser/entities.yml",
            "missing-file",
        ),
    ],
)
def test_odd_yaml_never_crashes(
    evidence_kit: Path, capsys: pytest.CaptureFixture[str], name: str, old: str, new: str, code: str
) -> None:
    mutate(evidence_kit, name, old, new)
    assert any(i.code == code for i in errors_of(evidence_kit))
    assert main(["validate", str(evidence_kit / "page-check.yaml")]) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_broken_category_still_checks_its_vendor_registry(kit: Path) -> None:
    mutate(kit, "panel.yml", "  k: 3\n", "  k: three\n")
    mutate(kit, "entities.yml", "splunk_es:", "Splunk-ES:")
    errors = errors_of(kit)  # validated via page-check.yaml, two hops away
    assert only_error(errors, loc="answer.k").file == kit / "panel.yml"
    assert only_error(errors, loc="entities.Splunk-ES").file == kit / "entities.yml"


def test_broken_panel_still_checks_its_providers(kit: Path) -> None:
    mutate(kit, "providers.yml", "results_k: 10", "results_k: ten", first_only=True)
    mutate(kit, "panel.yml", "entities: ./entities.yml", "entities: ./nope.yaml")
    errors = errors_of(kit)
    assert only_error(errors, code="missing-file").loc == "category.entities"
    assert only_error(errors, loc="providers[0].whitebox.results_k").file == kit / "providers.yml"


@pytest.mark.parametrize(
    ("name", "old", "new", "typo", "suggestion"),
    [
        ("page-check.yaml", "\ntarget:", "\ntarge:", "targe", "target"),
        ("providers.yml", "\nproviders:", "\nprovider:", "provider", "providers"),
    ],
)
def test_top_level_typo_still_detects_the_kind(
    kit: Path, name: str, old: str, new: str, typo: str, suggestion: str
) -> None:
    mutate(kit, name, old, new)
    error = only_error(errors_of(kit, name), code="unknown-key")
    assert error.loc == typo
    assert f"did you mean '{suggestion}'?" in error.message


@pytest.mark.parametrize(
    ("old", "new", "loc", "message"),
    [
        (
            "max_quote_chars: 300",
            "max_quote_chars: 100000",
            "untrusted_content.max_quote_chars",
            "less than or equal to 300",
        ),
        (
            "allowed_tags: [p,",
            "allowed_tags: [img, meta, p,",
            "edits.inserted_html",
            "not permitted by GOVERNANCE §4: img, meta",
        ),
        (
            "allowed_attributes: {a: [href]",
            "allowed_attributes: {a: [href, title]",
            "edits.inserted_html",
            "not permitted by GOVERNANCE §4: title",
        ),
    ],
)
def test_governance_cannot_be_widened(
    kit: Path, old: str, new: str, loc: str, message: str
) -> None:
    mutate(kit, "governance.yaml", old, new)
    error = only_error(errors_of(kit, "governance.yaml"))
    assert error.loc == loc
    assert message in error.message


def test_fetcher_must_be_polite(kit: Path) -> None:
    agent = '"brao/0.1 (+https://github.com/braoai/brao)"'
    mutate(kit, "providers.yml", agent, '"Mozilla/5.0 Chrome/130"')
    mutate(kit, "providers.yml", "per_domain_rps: 1", "per_domain_rps: 500")
    errors = errors_of(kit, "providers.yml")
    assert {i.loc for i in errors} == {"web.fetcher.user_agent", "web.fetcher.per_domain_rps"}


def test_ignoring_robots_txt_is_flagged(kit: Path) -> None:
    mutate(kit, "providers.yml", "respect_robots: true", "respect_robots: false")
    report = validate_path(kit / "providers.yml")
    assert report.errors == []
    assert any(i.loc == "web.fetcher.respect_robots" for i in report.warnings)


def test_ids_reject_a_trailing_newline(kit: Path) -> None:
    mutate(kit, "entities.yml", "splunk_es:", '"splunk_es\\n":')
    assert "lowercase" in only_error(errors_of(kit, "entities.yml")).message


def test_unquoted_version_gets_a_hint(kit: Path) -> None:
    mutate(kit, "page-check.yaml", 'version: "0.1"', "version: 0.1")
    assert 'quote it: version: "0.1"' in only_error(errors_of(kit)).message


def test_a_directory_is_not_a_config(tmp_path: Path) -> None:
    assert only_error(validate_path(tmp_path).errors).message == "not a file (a directory)"


@pytest.mark.parametrize("prompt", ["{category}", "{answer}", "{category} {answer} {other}"])
def test_extractor_prompt_placeholders(kit: Path, prompt: str) -> None:
    (kit / "extract.md").write_text(prompt)
    mutate(kit, "panel.yml", "answer:", "answer:\n  extractor_prompt: extract.md")
    error = only_error(errors_of(kit, "panel.yml"))
    assert error.loc == "answer.extractor_prompt"
    assert "{category} and {answer}" in error.message


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "api_key_env: GEMINI_API_KEY",
            "api_key_env: GEMINI_API_KEY\n    blackbox: {web_search: native}",
            "supporting models only",
        ),
        (
            "api_key_env: GEMINI_API_KEY",
            "api_key_env: GEMINI_API_KEY\n    whitebox: {search: brave, results_k: 5, max_fetches: 3, page_chars: 1000, max_steps: 5}",
            "supporting models only",
        ),
        (
            "blackbox: {web_search: native}",
            "blackbox: {web_search: native, page_reading: false}",
            "OpenAI's web search reads pages by itself",
        ),
        (
            "{web_search: native, page_reading: true}",
            "{web_search: native, page_reading: true, max_page_reads: 2}",
            "unknown key 'max_page_reads'",
        ),
        (
            "{web_search: native, page_reading: true}",
            "{web_search: native, page_reading: true, max_searches: 2}",
            "unknown key 'max_searches'",
        ),
    ],
)
def test_blackbox_options_the_provider_api_lacks(
    kit: Path, old: str, new: str, message: str
) -> None:
    mutate(kit, "providers.yml", old, new)
    error = only_error(errors_of(kit, "providers.yml"))
    assert message in error.message


def test_unknown_answer_setting_reports_its_yaml_key(kit: Path) -> None:
    mutate(kit, "panel.yml", "answer:\n", "answer:\n  word_limit: 12\n")
    error = only_error(errors_of(kit, "panel.yml"))
    assert error.code == "unknown-key"
    assert error.loc == "answer.word_limit"
