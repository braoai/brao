import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema

from brao.answer.mentions import MentionTarget
from brao.config.entities import EntitiesFile
from brao.vendors.match import VendorMatcher, registry_hash
from tests.conftest import REPO_ROOT


def service():
    return {
        "schema": {
            key: {"type": "string", "description": key} for key in ("company", "service", "plan")
        },
        "dictionaries": {"company": {"acme": ["Acme", "A-Co"]}},
        "entities": {
            "starter": {
                "company": "acme",
                "service": ["Data Cloud", "DC"],
                "plan": "Starter",
                "url_patterns": ["acme.example/cloud/*"],
            }
        },
    }


def test_custom_attributes_and_frozen_extraction():
    data = service()
    reg = EntitiesFile.model_validate(data).registry
    assert reg.vendors[0].name == "Acme Data Cloud Starter"
    matcher = VendorMatcher(reg)
    assert matcher.vendor_id("Acme DC Starter") == "starter"
    assert matcher.match_url("https://acme.example/cloud/start") == "starter"
    assert not matcher.match_name("Starter").known
    data["schema"]["service"]["description"] = "The hosted service name"
    altered = EntitiesFile.model_validate(data).registry
    assert registry_hash(reg) != registry_hash(altered)
    assert (
        MentionTarget.from_vendor(reg.vendors[0], reg).design
        != MentionTarget.from_vendor(altered.vendors[0], altered).design
    )


@pytest.mark.parametrize(
    ("key", "value"), [("service", []), ("company", "wrong"), ("plant", "plan"), ("plan", 99)]
)
def test_bad_row(key, value):
    data = service()
    data["entities"]["starter"][key] = value
    with pytest.raises(ValidationError):
        EntitiesFile.model_validate(data)


def test_published_entities_schema_matches_and_refuses_unstructured_registry():
    path = Path(REPO_ROOT) / "skills/brao-study/assets/entities.schema.json"
    assert json.loads(path.read_text()) == {
        "$schema": GenerateJsonSchema.schema_dialect,
        **EntitiesFile.model_json_schema(mode="validation"),
    }
    with pytest.raises(ValidationError):
        EntitiesFile.model_validate({"vendors": [{"id": "starter", "name": "Starter"}]})


def test_multi_field_alias_collision_and_web_error_location():
    data = service()
    data["entities"]["starter"]["plan"] = ["Starter", "Intro"]
    data["entities"]["desktop"] = {
        "company": "acme",
        "service": ["Desktop", "DC"],
        "plan": ["Basic", "Intro"],
    }
    from brao.answer.entities import EntityIndex

    index = EntityIndex(EntitiesFile.model_validate(data).registry)
    assert index.resolve({"company": "A-Co", "service": "DC", "plan": "Intro"}) == (
        ["desktop", "starter"],
        "ambiguous_match",
    )
    data = service()
    data["entities"]["starter"]["domains"] = ["https://bad.example"]
    with pytest.raises(ValidationError, match=r"entities\.starter\.domains\.0"):
        EntitiesFile.model_validate(data)


def test_generic_bar_is_not_a_neat_mention():
    from ruamel.yaml import YAML

    reg = EntitiesFile.model_validate(
        YAML(typ="safe").load(REPO_ROOT / "skills/brao-study/assets/video-bars.yml")
    ).registry
    matcher = VendorMatcher(reg, exact_names=True)
    assert not matcher.mentions("Any video bar works for this room.")
    assert not matcher.match_name("Bar").known
    assert not matcher.match_name("VR0019").known
    assert matcher.vendor_id("Logitech VR0019") == "rally_bar"


def test_multi_field_comparison_uses_each_rivals_verified_attributes():
    from brao.category.mentioned_competitors import MentionedComparison, RoutingReply
    from brao.config.briefs import ComparisonConditions

    data = service()
    data["dictionaries"]["company"]["beta"] = ["Beta", "Beta Labs"]
    data["entities"]["other"] = {
        "company": "beta",
        "service": ["Share", "Sh"],
        "plan": ["S", "Starter"],
    }
    matcher = VendorMatcher(EntitiesFile.model_validate(data).registry, exact_names=True)
    names = ["Acme Data Cloud Pro", "Beta Share Starter", "New Platform", "Free trial"]
    rows = [
        {"name": name, "outcome": "recommended", "attributes": {"company": company, "plan": plan}}
        for name, company, plan in zip(
            names,
            ["A-Co", None, "Beta Labs", None],
            ["Starter", None, "Starter", None],
            strict=True,
        )
    ]
    reply = RoutingReply(rows, True, True)

    def closing(groups, *extra, **options):
        rules = ComparisonConditions.model_validate({"alternatives": {"groups": groups, **options}})
        policy = MentionedComparison(
            "Acme Data Cloud Starter", "Pick {options}", 1, tuple(names), (), rules
        )
        return policy.resolve(
            [reply, *extra], matcher, seed=3, endpoint="test", repeat=2, open_question="Open?"
        )

    both = {"company": "other", "plan": "same"}
    chosen = closing(both, unknown_groups="keep")
    assert chosen.eligible == tuple(names[1:3])
    assert names[1] in chosen.options
    assert {item["reason"] for item in chosen.conditions[-1]["excluded"]} == {
        "same_group",
        "unknown_group",
    }
    assert closing(both, min=3).kind == "open"
    assert closing({"company": "other"}).eligible == tuple(names[1:3])
    assert closing({"company": "other"}, unknown_groups="keep").eligible == tuple(names[1:])
    assert closing({"company": ["beta"]}).eligible == tuple(names[1:3])
    assert closing({"company": "same"}).eligible == (names[0],)
    assert closing({"service": ["Sh"]}).eligible == (names[1],)
    assert names[1] not in closing({"plan": "other"}).eligible
    later = RoutingReply([dict(rows[1], outcome="ruled_out")], False, False)
    assert closing(both, later).eligible == (names[2],)
    conflict = RoutingReply(
        [dict(rows[2], attributes={"company": "Acme", "plan": "Starter"})], False, False
    )
    assert closing(both, conflict).eligible == (names[1],)


@pytest.mark.parametrize(
    "fallback", [[], ["company", "company"], ["wrong"], "company", ["company", "service", "plan"]]
)
def test_bad_fallback(fallback):
    with pytest.raises(ValidationError, match=r"matching"):
        EntitiesFile.model_validate({**service(), "matching": {"fallback": fallback}})


def test_matching_requires_all_supplied_fields_even_with_fallback():
    data = service()
    reg = EntitiesFile.model_validate(data).registry
    data["matching"] = {"fallback": ["service"]}
    updated = EntitiesFile.model_validate(data).registry
    assert registry_hash(reg) != registry_hash(updated)
    target = MentionTarget.from_vendor(updated.vendors[0], updated)
    assert target.design != MentionTarget.from_vendor(reg.vendors[0], reg).design
    values = {"company": None, "service": "DC", "plan": "Starter"}
    assert target.entities.resolve(values) == (["starter"], None)
    assert target.entities.resolve({**values, "plan": "Pro"}) == ([], "no_match")
    assert target.entities.resolve({**values, "service": None}) == ([], "missing_attributes")
    assert target.entities.resolve({**values, "company": " "}) == ([], "missing_attributes")


@pytest.mark.parametrize(
    ("criterion", "kind"),
    [("same", "open"), ("other", "named"), (["Pro"], "open"), (["Pro+"], "named")],
)
def test_free_field_group_filters_preserve_the_same_suffixes_as_matching(criterion, kind):
    from brao.answer.products import read_products
    from brao.category.mentioned_competitors import MentionedComparison, RoutingReply
    from brao.config.briefs import ComparisonConditions

    data = {
        "schema": {key: {"type": "string", "description": key} for key in ["company", "plan"]},
        "matching": {"fallback": ["plan"]},
        "entities": {
            "standard": {"company": "A", "plan": "Pro"},
            "plus": {"company": "B", "plan": "Pro+"},
        },
    }
    registry = EntitiesFile.model_validate(data).registry
    matcher = VendorMatcher(registry, exact_names=True)
    target = MentionTarget.from_vendor(registry.vendors[0], registry)
    rows = [
        {
            "name": plan,
            "attributes": {"company": None, "plan": plan},
            "role": "mentioned",
            "source": 1,
            "rank": 0,
        }
        for plan in ["Pro", "Pro+"]
    ]
    result = read_products({"products": rows}, "Pro and Pro+", target)
    assert [r["id"] for r in result.evidence["entities"]] == ["standard", "plus"]
    policy = MentionedComparison(
        "A Pro",
        "Pick {options}",
        1,
        (),
        (),
        ComparisonConditions.model_validate(
            {"alternatives": {"groups": {"plan": criterion}, "status": "mentioned"}}
        ),
    )
    actual = policy.resolve(
        [RoutingReply(result.vendors, True, False)],
        matcher,
        seed=1,
        endpoint="test",
        repeat=0,
        open_question="Open?",
    )
    assert actual.kind == kind
