from __future__ import annotations

import pytest

from brao.redact import REDACTED, looks_like_secret, redact

# Built at runtime so the repository never contains strings shaped like real credentials.
FAKE_SECRETS = [
    "sk-" + "ant-api03-" + "A1b2" * 10,
    "sk-" + "proj-" + "Z9y8" * 8,
    "AI" + "za" + "Sy" + "x" * 33,
    "gh" + "p_" + "a" * 36,
    "AK" + "IA" + "ABCDEFGHIJKLMNOP",
]


@pytest.mark.parametrize("secret", FAKE_SECRETS)
def test_known_credential_shapes_are_detected_and_redacted(secret: str) -> None:
    text = f"value: {secret} (end)"
    assert looks_like_secret(text)
    assert secret not in redact(text)
    assert REDACTED in redact(text)


@pytest.mark.parametrize(
    "text",
    [
        "ANTHROPIC_API_KEY",
        "task-very-long-name-with-many-parts-x",  # "sk-" inside a word is not a key
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",  # sha256
        "analytics-calibration-v1",
    ],
)
def test_ordinary_values_are_not_secrets(text: str) -> None:
    assert not looks_like_secret(text)
    assert redact(text) == text


def test_values_of_secret_env_vars_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_SERVICE_TOKEN", "plain-looking-value-123")
    monkeypatch.setenv("SHORT_API_KEY", "abc")  # too short to redact safely
    monkeypatch.setenv("LOG_LEVEL_SETTING", "plain-looking-other-456")
    out = redact("a plain-looking-value-123 b abc c plain-looking-other-456")
    assert out == f"a {REDACTED} b abc c plain-looking-other-456"


def test_values_of_env_vars_named_in_configs_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    from brao.config import validate_path
    from tests.conftest import EXAMPLES

    monkeypatch.setenv("SERP_API_KEY", "serp-value-12345678")
    validate_path(EXAMPLES / "panel.yml")  # registers every api_key_env it names
    assert redact("x serp-value-12345678 y") == f"x {REDACTED} y"
