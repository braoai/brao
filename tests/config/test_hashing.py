"""harness_hash: what changes agent behaviour changes the hash, nothing else does."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from brao.config import ConfigKind, LoadedConfig, validate_path
from brao.config.hashing import HARNESS_VERSION, Harness, canonical_json, harness_hash
from brao.config.loader import resolve_runtime
from brao.prompts import template_path
from tests.conftest import EXAMPLES

INTENTS = "f" * 64


def loaded(calibration_path: Path) -> tuple[LoadedConfig, LoadedConfig]:
    report = validate_path(calibration_path)
    assert report.errors == []
    (panel,) = report.configs(ConfigKind.PANEL)
    (profiles,) = report.configs(ConfigKind.PROVIDERS)
    return replace(panel, model=resolve_runtime(panel, profiles)), panel


def override_templates(kit: Path) -> None:
    prompts = kit / "prompts"
    prompts.mkdir(exist_ok=True)
    for name in ("whitebox_system", "shortlist_extractor"):
        (prompts / f"{name}.md").write_bytes(template_path(name, kit).read_bytes())
    edit(kit / "panel.yml", "  k: 3", "  k: 3\n  extractor_prompt: prompts/shortlist_extractor.md")
    tools = kit / "providers.yml"
    tools.write_text(
        tools.read_text().replace(
            "    whitebox:", "    whitebox:\n      system_prompt: prompts/whitebox_system.md"
        )
    )


def hashes(calibration_path: Path) -> dict[tuple[str, Harness], str]:
    calibration, category = loaded(calibration_path)
    return {
        (provider, harness): harness_hash(
            calibration, category, provider=provider, harness=harness, intents_hash=INTENTS
        )
        for provider in ("anthropic", "openai")
        for harness in ("bb", "wb", "replay")
    }


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_hashes_are_distinct_per_provider_and_harness() -> None:
    values = hashes(EXAMPLES / "panel.yml")
    assert len(set(values.values())) == len(values)


def test_hash_does_not_depend_on_where_the_files_live(kit: Path) -> None:
    assert hashes(kit / "panel.yml") == hashes(EXAMPLES / "panel.yml")


def test_graybox_limits_do_not_change_native_runs(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(
        kit / "providers.yml",
        "api_key_env: OPENAI_API_KEY",
        "api_key_env: OPENAI_API_KEY\n    graybox: {page_chars: 50000, turn_chars: 70000}",
    )
    assert hashes(kit / "panel.yml") == before


@pytest.mark.parametrize(
    ("old", "new", "affected"),
    [
        ("api_key_env: BRAVE_API_KEY", "api_key_env: BRAVE_API_KEY, storage_rights: true", "none"),
        ("api_key_env: BRAVE_API_KEY", "api_key_env: BRAVE_API_KEY, language: de", "search"),
        ("    timeout_s: 20", "    timeout_s: 20\n    max_bytes: 10000", "fetch"),
        ("    timeout_s: 20", "    timeout_s: 20\n    max_redirects: 2", "fetch"),
        ("    dns: system", "    dns: cloudflare", "fetch"),
    ],
)
def test_web_settings_hash_only_affected_harnesses(kit: Path, old, new, affected) -> None:
    path = kit / "panel.yml"
    before = hashes(path)
    edit(kit / "providers.yml", old, new)
    after = hashes(path)
    for (provider, harness), value in before.items():
        changed = (affected == "fetch" and harness != "bb") or (
            affected == "search" and harness == "wb" and provider == "anthropic"
        )
        assert (after[provider, harness] != value) == changed


def test_omitted_dns_preserves_system_mode_hashes(kit: Path) -> None:
    path = kit / "panel.yml"
    before = hashes(path)
    edit(kit / "providers.yml", "    dns: system", "    # dns: system")
    assert hashes(path) == before


def test_budget_concurrency_and_storage_do_not_change_the_hash(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(kit / "panel.yml", "usd_total: 60", "usd_total: 5000")
    edit(kit / "providers.yml", "concurrency: {anthropic: 4,", "concurrency: {anthropic: 16,")
    edit(kit / "panel.yml", "blobs: ../../runs/blobs", "blobs: ../../elsewhere/blobs")
    assert hashes(kit / "panel.yml") == before


def test_system_prompt_content_changes_white_box_hashes_only(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    override_templates(kit)
    prompt = kit / "prompts" / "whitebox_system.md"
    prompt.write_text(prompt.read_text() + "\nBe concise.\n")
    after = hashes(kit / "panel.yml")
    for (provider, harness), value in before.items():
        assert (after[(provider, harness)] != value) == (harness != "bb"), (provider, harness)


def test_extractor_prompt_changes_every_hash(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    override_templates(kit)
    prompt = kit / "prompts" / "shortlist_extractor.md"
    prompt.write_text(prompt.read_text() + "\nKeep original product names.\n")
    after = hashes(kit / "panel.yml")
    assert all(after[key] != value for key, value in before.items())


def test_posthoc_k_does_not_change_paid_run_keys(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(kit / "panel.yml", "  k: 3", "  k: 5")
    assert hashes(kit / "panel.yml") == before


def test_extractor_model_invalidates_origin_provider_cost_samples(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(kit / "panel.yml", "extractor: openai/gpt-6.1-sol", "extractor: openai/changed-model")
    after = hashes(kit / "panel.yml")
    for (provider, harness), value in before.items():
        # A model used as an assistant elsewhere keeps its original assignment.
        assert (after[provider, harness] != value) == (provider == "anthropic")


def test_white_box_parameters_and_intents_change_the_hash(kit: Path) -> None:
    calibration, category = loaded(kit / "panel.yml")
    wb = harness_hash(
        calibration, category, provider="anthropic", harness="wb", intents_hash=INTENTS
    )
    other_intents = harness_hash(
        calibration, category, provider="anthropic", harness="wb", intents_hash="e" * 64
    )
    assert wb != other_intents
    edit(kit / "providers.yml", "max_fetches: 6", "max_fetches: 5")
    calibration, category = loaded(kit / "panel.yml")
    assert wb != harness_hash(
        calibration, category, provider="anthropic", harness="wb", intents_hash=INTENTS
    )


def test_unknown_provider() -> None:
    calibration, category = loaded(EXAMPLES / "panel.yml")
    with pytest.raises(KeyError):
        harness_hash(calibration, category, provider="mistral", harness="bb", intents_hash=INTENTS)


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 1, "a": [1, "é"]}) == canonical_json({"a": [1, "é"], "b": 1})
    assert canonical_json({"a": "é"}) == '{"a":"é"}'


def test_direct_execution_only_changes_anthropic_blackbox_hash(kit: Path) -> None:
    path = kit / "panel.yml"
    before = hashes(path)
    edit(
        kit / "providers.yml",
        "page_reading: true",
        "page_reading: true, tool_execution: provider_default",
    )
    assert hashes(path) == before
    edit(kit / "providers.yml", "tool_execution: provider_default", "tool_execution: direct")
    after = hashes(path)
    for key, value in before.items():
        assert (after[key] != value) == (key == ("anthropic", "bb"))


def test_line_endings_and_bom_do_not_change_the_hash(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    override_templates(kit)
    for prompt in (kit / "prompts").glob("*.md"):
        text = prompt.read_text()
        prompt.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())
    assert hashes(kit / "panel.yml") == before


def test_web_access_changes_white_box_hashes_only(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(kit / "providers.yml", "timeout_s: 20", "timeout_s: 5")
    after = hashes(kit / "panel.yml")
    for (provider, harness), value in before.items():
        assert (after[(provider, harness)] != value) == (harness != "bb"), (provider, harness)


def test_replay_mode_changes_the_white_box_hash(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(kit / "providers.yml", "mode: record", "mode: replay")
    assert hashes(kit / "panel.yml")[("anthropic", "wb")] != before[("anthropic", "wb")]
    edit(kit / "providers.yml", "mode: replay", "mode: live")  # live and record: same live web
    assert hashes(kit / "panel.yml") == before


def test_harness_code_version_changes_the_hash(monkeypatch: pytest.MonkeyPatch) -> None:
    before = hashes(EXAMPLES / "panel.yml")
    monkeypatch.setitem(HARNESS_VERSION, "wb", HARNESS_VERSION["wb"] + 1)
    after = hashes(EXAMPLES / "panel.yml")
    assert after[("anthropic", "wb")] != before[("anthropic", "wb")]
    assert after[("anthropic", "bb")] == before[("anthropic", "bb")]


def test_replay_ignores_search_settings(kit: Path) -> None:
    before = hashes(kit / "panel.yml")
    edit(kit / "providers.yml", "results_k: 10", "results_k: 7")
    after = hashes(kit / "panel.yml")
    assert after[("anthropic", "replay")] == before[("anthropic", "replay")]
    assert after[("anthropic", "wb")] != before[("anthropic", "wb")]
