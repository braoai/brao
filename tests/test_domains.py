from __future__ import annotations

import pytest

from brao.domains import host, host_and_path, psl_version, registrable_domain


@pytest.mark.parametrize(
    ("url", "domain"),
    [
        ("https://www.splunk.com/en_us/", "splunk.com"),
        ("https://learn.microsoft.com/en-us/azure/sentinel/", "microsoft.com"),
        ("https://docs.example.co.uk/a", "example.co.uk"),
        ("https://chronicle.security/", "chronicle.security"),
        ("http://user.github.io/page", "user.github.io"),  # a private suffix: each user is a site
        ("ftp://example.com/x", None),
        ("not a url", None),
    ],
)
def test_registrable_domain_offline(url: str, domain: str | None) -> None:
    assert registrable_domain(url) == domain


def test_host_and_path() -> None:
    assert host("https://WWW.Example.com:8080/x") == "example.com"
    assert host_and_path("https://www.microsoft.com") == "microsoft.com/"
    assert psl_version()
