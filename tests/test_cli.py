"""Check CLI coverage in the shared seller skill and README setup instructions."""

import re
from typing import Any

import pytest
from typer.main import get_command

from brao import __version__
from brao.cli import app, main
from tests.conftest import EXAMPLES, REPO_ROOT

CHECK = str(EXAMPLES / "page-check.yaml")


def command_paths(group: Any, prefix: str = "") -> set[str]:
    paths = set()
    for name, sub in group.commands.items():
        path = (prefix + " " + name).strip()
        paths.update(command_paths(sub, path) if hasattr(sub, "commands") else {path})
    return paths


def test_public_surface_matches_shared_skill_including_hidden_routes():
    skills = REPO_ROOT / "skills/brao-study"
    text = "\n".join(p.read_text() for p in skills.rglob("*.md"))
    groups = r"answers|check|plan|report|research|run|skill|study|web"
    # Group options such as "brao report --help" are not subcommands.
    command = r"[a-z][a-z-]*"
    matches = re.findall(
        rf"\bbrao (validate|enumerate|(?:check facts|answers review) {command}|(?:{groups}) {command})\b",
        text,
    )
    # Installation happens before the agent can read the skill.
    readme = (REPO_ROOT / "README.md").read_text()
    for agent in ("codex", "claude-code"):
        assert f"brao skill install --agent {agent}" in readme
    assert "skill install" not in matches
    assert command_paths(get_command(app)) == set(matches) | {"skill install"}


@pytest.mark.parametrize("path", sorted(command_paths(get_command(app))))
def test_every_command_has_help(path, capsys):
    assert main([*path.split(), "--help"]) == 0
    help_text = capsys.readouterr().out
    assert "Usage:" in help_text
    assert not re.search(r"white[-_ ]?box|\bwb\b|--harness", help_text, re.I)


@pytest.mark.parametrize(
    "path",
    [
        "research",
        "research bundle",
        "research branch",
        "check branch",
        "check order-families",
        "check test",
        "check run",
        "check bundle",
        "check families",
        "plan families",
        "check agreement",
        "check baseline",
        "report run",
        "calibrate",
        "intents",
        "vendors",
        "export",
        "web replay",
        "web replay-map",
        "web search",
        "answers audit",
        "run orders",
    ],
)
def test_removed_command_never_dispatches(path, tmp_path, capsys):
    assert main([*path.split(), str(tmp_path / "study.yaml"), "--approve-usd", "10"]) == 1
    assert "No such command" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("group", ["check", "report", "skill", "study"])
def test_bare_config_does_not_dispatch(group, capsys):
    assert main([group, CHECK]) == 1
    assert "No such command" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "rejected"),
    [
        ("run scenarios --box wb", "--box"),
        ("run agreement --box whitebox", "--box"),
        ("enumerate --per-order", "--per-order"),
        ("enumerate --traversal", "--traversal"),
        ("plan sample-size --traversal", "--traversal"),
        ("report funnel --stage traversal", "traversal"),
        ("answers reextract --stage traversal", "traversal"),
        ("check smoke --box both", "--box"),
        ("check smoke --box wb", "--box"),
        ("check compare-modes --harness wb", "--harness"),
        ("answers recover --box wb", "--box"),
        ("answers reextract --box wb", "--box"),
        ("report funnel --box both", "--box"),
        ("plan sample-size saved.json --harness wb", "--harness"),
        ("study test --buyer-check b.yml --scenario one", "--graybox"),
        ("study test --fact price", "--fact"),
    ],
)
def test_retired_harness_is_rejected_before_loading_a_study(
    command, rejected, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert main(command.split()) == 1
    assert rejected in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "command",
    [
        ["run", "scenarios", "--box", "bb"],
        ["run", "agreement", "--box", "graybox"],
        ["enumerate"],
    ],
)
def test_supporting_google_profile_cannot_be_selected_as_an_assistant(command, capsys):
    study = EXAMPLES.parent / "analytics/study.yml"
    assert main([*command, str(study), "--provider", "google", "--dry-run"]) == 1
    error = capsys.readouterr().err
    assert all(word in error for word in ("--provider", "google", "anthropic", "openai"))


@pytest.mark.parametrize(("agent", "folder"), [("codex", ".agents"), ("claude-code", ".claude")])
def test_install_skill_in_study_directory(tmp_path, monkeypatch, agent, folder):
    monkeypatch.chdir(tmp_path)
    args = ["skill", "install", "--agent", agent]
    assert main(args) == 0
    installed = tmp_path / folder / "skills/brao-study"
    assert installed.is_symlink()
    assert (installed / "SKILL.md").is_file()
    assert (installed / "references/scenarios.md").is_file()
    assert main(["validate", str(installed / "assets/study.yml"), "--strict"]) == 0
    assert main(args) == 0


@pytest.mark.parametrize("existing", ["directory", "dangling_link"])
def test_install_skill_preserves_existing_entry(tmp_path, monkeypatch, capsys, existing):
    monkeypatch.chdir(tmp_path)
    entry = tmp_path / ".claude/skills/brao-study"
    entry.parent.mkdir(parents=True)
    if existing == "directory":
        entry.mkdir()
        (entry / "SKILL.md").write_text("Local skill")
    else:
        entry.symlink_to(tmp_path / "old-environment", target_is_directory=True)
    assert main(["skill", "install", "--agent", "claude-code"]) == 2
    assert "already exists" in capsys.readouterr().err
    if existing == "directory":
        assert (entry / "SKILL.md").read_text() == "Local skill"
    else:
        assert entry.readlink() == tmp_path / "old-environment"


def test_help_and_version(capsys):
    assert main([]) == 0
    assert "validate" in capsys.readouterr().out
    assert main(["check", "-h"]) == 0
    assert "control" in capsys.readouterr().out
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == f"brao {__version__}\n"


def test_validate(capsys):
    assert main(["validate", CHECK]) == 0
    assert "OK: 0 errors" in capsys.readouterr().out
    assert main(["validate", CHECK, "--strict"]) == 2
    assert "warnings count as errors" in capsys.readouterr().err


@pytest.mark.parametrize(
    "command", [["check", "control"], ["check", "smoke"], ["run", "scenarios"]]
)
def test_study_path_defaults_to_working_directory_and_accepts_any_filename(
    kit, monkeypatch, capsys, command
):
    directory = kit.parent / "analytics"
    monkeypatch.chdir(directory)
    original = directory / "study.yml"
    assert main([*command, "--dry-run"]) == 0
    expected = capsys.readouterr().out
    other = original.rename(directory / "seller-pilot.yaml")
    assert main([*command, str(other), "--dry-run"]) == 0
    assert capsys.readouterr().out == expected


def test_validate_finds_study_without_path(kit, monkeypatch, capsys):
    monkeypatch.chdir(kit.parent / "analytics")
    assert main(["validate", "--strict"]) == 0
    assert "OK: 0 errors" in capsys.readouterr().out


def test_usage_and_missing_config(capsys):
    assert main(["check", "control", CHECK, "--approve-usd", "nan"]) == 1
    assert "finite" in capsys.readouterr().err
    assert main(["check", "control", "missing.yaml"]) == 2
    assert "not found" in capsys.readouterr().err
