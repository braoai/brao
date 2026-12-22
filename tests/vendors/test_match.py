"""Vendor matching (M2 acceptance criteria and the registry traps)."""

from __future__ import annotations

import pytest

from brao.config import ConfigKind, validate_path
from brao.config.category import EntityRegistry
from brao.config.entities import EntitiesFile
from brao.vendors.match import VendorMatcher, registry_hash
from tests.conftest import EXAMPLES


@pytest.fixture(scope="module")
def matcher() -> VendorMatcher:
    (vendors,) = validate_path(EXAMPLES / "entities.yml").configs(ConfigKind.ENTITIES)
    assert isinstance(vendors.model, EntitiesFile)
    return VendorMatcher(vendors.model.registry)


@pytest.mark.parametrize(
    ("name", "vendor", "method"),
    [
        ("Azure Sentinel", "microsoft_sentinel", "exact"),
        ("Microsoft Sentinel (formerly Azure Sentinel)", "microsoft_sentinel", "contained"),
        ("SentinelOne", "sentinelone", "exact"),
        ("Sentinel One", "sentinelone", "exact"),
        ("SentinelOne Singularity Platform", "sentinelone", "exact"),
        ("LogRhythm", "exabeam", "exact"),
        ("LogRhythm (now Exabeam)", "exabeam", "contained"),
        ("Splunk Enterprise Security (ES)", "splunk_es", "contained"),
        ("splunk", "splunk_es", "exact"),
        ("Splunck", "splunk_es", "fuzzy"),
        ("Google SecOps (Chronicle)", "google_secops", "contained"),
    ],
)
def test_names(matcher: VendorMatcher, name: str, vendor: str, method: str) -> None:
    match = matcher.match_name(name)
    assert (match.vendor_id, match.method) == (vendor, method)


def test_sentinelone_is_never_microsoft_sentinel(matcher: VendorMatcher) -> None:
    for name in ("SentinelOne", "Sentinel One", "sentinel-one", "SentinelOne Singularity"):
        assert matcher.vendor_id(name) != "microsoft_sentinel", name


def test_unknown_names_map_to_other(matcher: VendorMatcher) -> None:
    assert matcher.match_name("Acme Log Platform").vendor_id == "other:acme log platform"
    assert not matcher.match_name("Acme Log Platform").known


@pytest.mark.parametrize(
    ("url", "vendor"),
    [
        (
            "https://www.microsoft.com/en-us/security/business/microsoft-sentinel",
            "microsoft_sentinel",
        ),
        ("https://learn.microsoft.com/en-us/azure/sentinel/overview", "microsoft_sentinel"),
        ("https://www.microsoft.com/en-us/", None),  # generic page of a multi-product domain
        ("https://www.microsoft.com/en-us/microsoft-365", None),
        ("https://logrhythm.com/products/", "exabeam"),
        ("https://www.splunk.com/en_us/products/enterprise-security.html", "splunk_es"),
        ("https://www.sentinelone.com/platform/", "sentinelone"),
        ("https://cloud.google.com/chronicle/docs", "google_secops"),
        ("https://cloud.google.com/bigquery", None),
    ],
)
def test_urls(matcher: VendorMatcher, url: str, vendor: str | None) -> None:
    assert matcher.match_url(url) == vendor


def test_mentions_in_free_text(matcher: VendorMatcher) -> None:
    text = "We run Splunk today and looked at Microsoft Sentinel; LogRhythm was too expensive."
    assert matcher.mentions(text) == {"splunk_es", "microsoft_sentinel", "exabeam"}
    assert (
        matcher.mentions("We need an analytics tool for a two-person security team in the EU")
        == set()
    )


def test_ambiguous_names_are_never_guessed() -> None:
    registry = EntityRegistry.model_validate(
        {
            "vendors": [
                {
                    "id": "acme_logs",
                    "name": "Acme Logs",
                    "aliases": ["Acme"],
                    "domains": ["acmelogs.com"],
                },
                {
                    "id": "acme_analytics",
                    "name": "Acme Analytics",
                    "aliases": ["Acme Cloud"],
                    "domains": ["acmeanalytics.com"],
                },
            ]
        }
    )
    match = VendorMatcher(registry).match_name("Acme Logs and Acme Analytics bundle")
    assert match.method == "ambiguous"
    assert match.candidates == ("acme_analytics", "acme_logs")
    assert not match.known


def test_registry_hash_changes_with_content() -> None:
    base = {"vendors": [{"id": "a", "name": "A", "domains": ["a.com"]}]}
    changed = {"vendors": [{"id": "a", "name": "A", "aliases": ["Alpha"], "domains": ["a.com"]}]}
    assert registry_hash(EntityRegistry.model_validate(base)) == registry_hash(
        EntityRegistry.model_validate(base)
    )
    assert registry_hash(EntityRegistry.model_validate(base)) != registry_hash(
        EntityRegistry.model_validate(changed)
    )


def test_group_aliases_do_not_change_product_identity_or_rank() -> None:
    from brao.calibration.data import matched_shortlist

    registry = EntityRegistry.model_validate(
        {
            "groups": {"logitech": {"aliases": ["Logitech"]}},
            "vendors": [
                {"id": "bar", "name": "Logitech Rally Bar", "aliases": ["VR0019"]},
                {"id": "bar2", "name": "Logitech Rally Bar 2", "aliases": ["VR0050"]},
            ],
        }
    )
    plain = VendorMatcher(EntityRegistry(vendors=registry.vendors))
    grouped = VendorMatcher(registry)
    names = ["Logitech Rally Bar (VR0019)", "Logitech Rally Bar Ultra"]
    for matcher in [plain, grouped]:
        assert matcher.vendor_id(names[0]) == "bar"
        assert matcher.vendor_id("Logitech Rally Bar VR0019") == "bar"
        assert not matcher.match_name(names[1]).known
        assert not matcher.match_name("Logitech Rally Bar (VR0050)").known
    assert matched_shortlist(names, grouped, 2) == matched_shortlist(names, plain, 2)
    assert not VendorMatcher(registry, legacy_groups=True).match_name(names[0]).known


def test_mention_aliases_avoid_ordinary_words() -> None:
    registry = EntityRegistry.model_validate(
        {
            "vendors": [
                {
                    "id": "close",
                    "name": "Close",
                    "aliases": ["Close CRM", "Close.io"],
                    "mention_aliases": ["Close CRM", "Close.io"],
                    "domains": ["close.com"],
                },
                {
                    "id": "twenty",
                    "name": "Twenty",
                    "mention_aliases": [],
                    "domains": ["twenty.com"],
                },
                {"id": "hubspot", "name": "HubSpot", "domains": ["hubspot.com"]},
            ]
        }
    )
    matcher = VendorMatcher(registry)
    brief = "We have twenty reps and want to close more deals; currently on HubSpot."
    assert matcher.mentions(brief) == {"hubspot"}
    assert matcher.mentions("We tried Close CRM last year") == {"close"}
    # shortlist names still match through name and aliases
    assert matcher.vendor_id("Close") == "close"
    assert matcher.vendor_id("Twenty") == "twenty"
