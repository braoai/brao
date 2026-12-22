from pathlib import Path

import pytest
from pydantic import ValidationError

from brao.config.calibration import Blackbox, Provider
from brao.runners.blackbox.factory import make_blackbox
from tests.config.test_hashing import edit, hashes, loaded


@pytest.mark.parametrize(
    "host",
    [
        "https://splunk.com",
        "splunk.com/path",
        "*.splunk.com",
        "splunk.com:443",
        "127.0.0.1",
        "localhost",
        "bad..com",
        "example.com.",
        " example.com",
        "éxample.com",
        "a" * 64 + ".com",
        "[::1]",
    ],
)
def test_domain_syntax_is_shared_by_search_and_fetch(host):
    with pytest.raises(ValidationError):
        Blackbox(web_search="native", allowed_domains=[host])


def test_policy_is_canonical_and_mutually_exclusive():
    b = Blackbox(web_search="native", allowed_domains=["B.com", "a.com", "b.com"])
    assert b.allowed_domains == ["a.com", "b.com"]
    for kwargs in (
        {"allowed_domains": []},
        {"blocked_domains": []},
        {"allowed_domains": ["a.com"], "blocked_domains": ["b.com"]},
    ):
        with pytest.raises(ValidationError):
            Blackbox(web_search="native", **kwargs)


def test_unsupported_providers_fail_and_factory_wires_policy(kit: Path):
    cal, _ = loaded(kit / "panel.yml")
    for p in cal.model.providers:
        data = p.model_dump()
        data["blackbox"]["allowed_domains"] = ["splunk.com"]
        if p.name == "anthropic":
            runner = make_blackbox(Provider.model_validate(data))
            assert all(t["allowed_domains"] == ["splunk.com"] for t in runner._tools(None))
        else:
            with pytest.raises(ValidationError, match="only for Anthropic"):
                Provider.model_validate(data)


def test_filter_hash_scope_defaults_and_canonicalization(kit: Path):
    path = kit / "panel.yml"
    before = hashes(path)
    edit(
        kit / "providers.yml",
        "page_reading: true}",
        "page_reading: true, allowed_domains: null, blocked_domains: null}",
    )
    assert hashes(path) == before
    edit(
        kit / "providers.yml",
        "allowed_domains: null",
        "allowed_domains: [splunk.com, MICROSOFT.com]",
    )
    after = hashes(path)
    assert {key for key in before if before[key] != after[key]} == {("anthropic", "bb")}
    edit(
        kit / "providers.yml",
        "[splunk.com, MICROSOFT.com]",
        "[microsoft.com, splunk.com, splunk.com]",
    )
    assert hashes(path) == after
