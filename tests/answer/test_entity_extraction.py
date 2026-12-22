import asyncio
import json

import pytest
from ruamel.yaml import YAML

from brao.answer.extractor import extract
from brao.answer.mentions import RECOMMENDATION_RULE, MentionTarget
from brao.answer.products import read_products
from brao.calibration.data import matched_shortlist
from brao.calibration.rank_metrics import seller_metrics
from brao.config.entities import EntitiesFile
from brao.llm.anthropic import AnthropicLLM
from brao.llm.fake import FakeLLM
from brao.llm.openai import OpenAILLM
from brao.vendors.match import VendorMatcher
from tests.conftest import REPO_ROOT
from tests.llm.test_anthropic import StandIn, response
from tests.llm.test_openai_google import OpenAIStandIn, openai_response

A = "Yealink MeetingBar A30"
B = "Yealink MeetingBar A40"
N = "Neat Bar Gen 2"


@pytest.fixture
def target():
    data = YAML(typ="safe").load(REPO_ROOT / "skills/brao-study/assets/video-bars.yml")
    # Simulate the original pilot before the seller registered A30.
    del data["entities"]["meetingbar_a30"]
    reg = EntitiesFile.model_validate(data).registry
    return MentionTarget.from_vendor(next(v for v in reg.vendors if v.id == "neat_bar_2"), reg)


def row(name, rank=0):
    brand, product = name.split(" ", 1)
    return {
        "name": name,
        "role": "recommended" if rank else "mentioned",
        "source": 1,
        "rank": rank,
        "attributes": {"manufacturer": brand, "product": product},
    }


@pytest.mark.parametrize(
    ("text", "role", "rank"),
    [
        (f"If you already use Teams, pilot {N}.", "recommended", 1),
        (f"{N} meets all your requirements.", "recommended", 1),
        (f"Both {N} and {B} meet your needs. Try {B} first.", "recommended", 2),
        (f"{N} has a 4K camera.", "mentioned", 0),
        (f"{N} would work for a smaller group.", "mentioned", 0),
        (f"I initially liked {N}, but I rule it out for this room.", "ruled_out", 0),
    ],
)
def test_recommendation_examples_use_one_role_and_one_call(target, text, role, rank):
    # Fixture labels stand in for the model. The same wording goes to the
    # extractor and the local grader must not reinterpret a caveat or a rank.
    products = [dict(row(N, rank), role=role)]
    if rank == 2:
        products.append(row(B, 1))
    llm = FakeLLM(lambda _: json.dumps({"products": products}))
    result = asyncio.run(
        extract(
            text,
            category_name="video bars",
            template="List options for {category}.\n{answer}",
            llm=llm,
            model="openai/test",
            mention_target=target,
        )
    )
    (prompt,) = llm.prompts
    assert prompt.count(RECOMMENDATION_RULE) == 1
    assert "changing or dropping a stated requirement" in prompt
    assert "unresolved condition" not in prompt
    assert result.company_mention["role"] == role
    assert result.names == ([B, N] if rank == 2 else [N] if rank else [])
    ids = matched_shortlist(result.names, VendorMatcher(target.registry), len(result.names))
    grade = seller_metrics("neat_bar_2", ids, result.product_grade)
    assert grade["recommended"] is (rank > 0)
    assert grade["rank"] == (rank or None)


def test_only_model_attributes_identify_a_product(target):
    text = "Yealink MeetingBar A30 или A40, Neat Bar Gen 2"
    data = {"products": [row(A, 1), dict(row(B, 2), name="A40"), row(N, 3)]}
    result = read_products(data, text, target)
    a, b, n = result.evidence["entities"]
    assert a["issue"] == "no_match"
    assert a["candidate_ids"] == []
    assert b["candidate_ids"] == ["meetingbar_a40"]
    assert b["id"] == "meetingbar_a40"
    assert b["quote"] == text
    assert n["id"] == "neat_bar_2"
    assert result.grade["rank_bounds"] == [2, 3]
    assert [r["name"] for r in result.partial_rivals.confirmed] == [B]
    # The same fields get the same ID in any language. Neither the quote nor
    # a misleading output label is a fallback for field matching.
    for quote in ("A40", "Я бы взял второй.", "No product names", "Cisco A40"):
        trial = read_products({"products": [dict(row(N, 1), name=B)]}, quote, target)
        assert trial.names == [N]
        assert trial.evidence["entities"][0]["quote"] == quote
    omitted = read_products({"products": [row(N, 1)]}, text, target)
    assert [v["name"] for v in omitted.vendors] == [N]


def test_cross_field_aliases_and_ambiguity():
    registry = EntitiesFile.model_validate(
        {
            "schema": {key: {"type": "string", "description": key} for key in ["maker", "model"]},
            "dictionaries": {"maker": {"logitech": ["Logitech", "Logi"], "another": ["Another"]}},
            "entities": {
                "rally": {"maker": "logitech", "model": ["Rally Bar", "VR0019", "Rally"]},
                "mini": {"maker": "logitech", "model": ["Rally Mini", "Rally"]},
                "other": {"maker": "another", "model": ["New", "VR0019"]},
            },
        }
    ).registry
    t = MentionTarget.from_vendor(registry.vendors[0], registry)
    for attrs, ids, issue in [
        ({"maker": " logI ", "model": "VR0019"}, ["rally"], None),
        ({"maker": "Logi", "model": "Rally"}, ["mini", "rally"], "ambiguous_match"),
        ({"maker": "Other", "model": "VR0019"}, [], "no_match"),
        ({"maker": None, "model": "Rally Bar"}, [], "missing_attributes"),
        ({"maker": "Logi", "model": "VR 0019"}, [], "no_match"),
        ({"maker": "Logi", "model": 123}, [], "invalid_entity_attributes"),
    ]:
        claim = dict(row("Logitech Rally Bar", 1), attributes=attrs)
        result = read_products({"products": [claim]}, "Logitech Rally Bar", t)
        trace = result.evidence["entities"][0]
        assert trace["candidate_ids"] == ids
        assert trace.get("issue") == issue
        assert (result.names == ["Logitech Rally Bar"]) == (issue is None)


def test_all_issues_are_retained_even_when_the_seller_is_unresolved(target):
    rows = [
        dict(row(N, 1), attributes={"product": "Unknown", "manufacturer": "Neat"}),
        row(A, 2),
        dict(row(B, 3), vendor_id="neat_bar_2"),
    ]
    result = read_products({"products": rows}, "Try all three.", target)
    assert result.names is None
    assert [r["issue"] for r in result.evidence["entities"]] == [
        "no_match",
        "no_match",
        "invalid_entity_fields",
    ]


def test_dynamic_schema_is_used_even_in_prompt_fallback(target):
    prompts = []

    def respond(prompt):
        prompts.append(prompt)
        return json.dumps({"products": [row(N, 1)]})

    result = asyncio.run(
        extract(
            N,
            category_name="bars",
            template="{answer} {category}",
            llm=FakeLLM(respond),
            model="test",
            mention_target=target,
        )
    )
    assert len(prompts) == 1
    assert "Video bar manufacturer" in prompts[0]
    assert "candidates" not in prompts[0]
    assert result.names == [N]
    assert target.product_version == 7
    schema = target.product_schema["properties"]["products"]["items"]
    assert "vendor_id" not in schema["required"]
    assert schema["properties"]["attributes"]["required"] == ["manufacturer", "product"]


@pytest.mark.parametrize(
    "attrs",
    [
        {"manufacturer": "Cisco", "product": "Bar Gen 2"},
        {"manufacturer": "Neat", "product": 1},
        {"manufacturer": "Neat", "product": "Bar Gen 2", "extra": "bonus"},
        {},
    ],
)
def test_invalid_or_conflicting_attributes_cannot_grant_credit(target, attrs):
    result = read_products({"products": [dict(row(N, 1), attributes=attrs)]}, N, target)
    assert result.names is None
    assert result.evidence["role"] == "unclear"


@pytest.mark.parametrize("enabled", [False, True])
def test_native_schema_or_one_prompt_call(target, enabled, monkeypatch):
    monkeypatch.setattr("brao.llm.litellm.supports_strict_schema", lambda _: enabled)
    for client, stub, model in [
        (AnthropicLLM(), StandIn(response()), "anthropic/test"),
        (
            OpenAILLM(),
            OpenAIStandIn(
                openai_response([{"type": "output_text", "text": "{}", "annotations": []}])
            ),
            "openai/test",
        ),
    ]:
        client._client = stub
        asyncio.run(
            client.complete_json(
                "read", model=model, max_tokens=900, effort="low", schema=target.product_schema
            )
        )
        (call,) = stub.calls
        output = call["output_config"] if model.startswith("anthropic") else call.get("text", {})
        if enabled:
            if model.startswith("anthropic"):
                from anthropic import transform_schema

                assert output["format"]["schema"] == transform_schema(target.product_schema)
            else:
                assert output["format"]["schema"] == target.product_schema
        else:
            assert "format" not in output


def test_buyer_name_search_and_contextual_grade_are_distinct(target):
    from brao.answer.mentions import mentioned

    registry = target.registry
    bar = MentionTarget.from_vendor(
        next(v for v in registry.vendors if v.id == "neat_bar"), registry
    )
    matcher = VendorMatcher(registry, exact_names=True)
    for answer in ["Any video bar works for this room.", "A different Neat Bar in a restaurant."]:
        literal = "Neat Bar" in answer
        assert ("neat_bar" in matcher.mentions(answer)) == literal
        assert mentioned(answer, "neat_bar", matcher, None, None) == literal
        response = {
            "products": [
                {
                    "name": "Neat Bar",
                    "role": "absent",
                    "rank": 0,
                    "source": 0,
                    "attributes": {"manufacturer": None, "product": None},
                }
            ]
        }
        fake = FakeLLM(lambda _, payload=response: json.dumps(payload))
        grade = asyncio.run(
            extract(
                answer,
                category_name="video bars",
                template="{answer} {category}",
                llm=fake,
                model="test",
                mention_target=bar,
            )
        )
        assert len(fake.prompts) == 1
        assert mentioned(answer, "neat_bar", matcher, bar, grade.company_mention) is False
    # The model owns interpretation. A fabricated but well-typed matching pair
    # is visible in the audit and does not trigger a Python reread of the quote.
    claim = read_products({"products": [row("Neat Bar", 1)]}, "Any video bar works.", bar)
    assert claim.names == ["Neat Bar"]


def test_long_entity_traces_are_stored_outside_the_ledger_span():
    from brao.answer.mentions import load_evidence, persist_evidence
    from brao.storage.ledger import clean_attributes

    class Store:
        async def blob(self, data, media_type):
            self.data = data
            return "a" * 64

        def available_text(self, key):
            assert key == "a" * 64
            return self.data

    store = Store()
    evidence = {"role": "mentioned", "quote": "продукт", "entities": [{"quote": "я" * 399}] * 32}
    attrs = clean_attributes({"company_mention": asyncio.run(persist_evidence(store, evidence))})
    assert load_evidence(store, attrs["company_mention"]) == evidence


@pytest.mark.parametrize("role", ["absent", "unclear"])
@pytest.mark.parametrize("seller_first", [False, True])
def test_unobserved_seller_never_overwrites_a_rival(target, role, seller_first):
    seller = dict(row(N), role=role, source=0, attributes={"manufacturer": None, "product": None})
    rival = row(B, 1)
    rows = [seller, rival] if seller_first else [rival, seller]
    result = read_products({"products": rows}, B, target)
    assert result.vendors == [
        {"name": B, "outcome": "recommended", "quote": B, "attributes": rival["attributes"]}
    ]
    assert result.evidence["role"] == role


@pytest.mark.parametrize("position", [3, 4])
def test_product_on_the_cutoff_boundary(target, position):
    from brao.calibration.rank_metrics import rank_hit

    names = ["Logitech Rally Bar", B, "Cisco Room Bar Pro"]
    names.insert(position - 1, N)
    claims = [row(name, i) for i, name in enumerate(names, 1)]
    result = read_products({"products": claims}, ", ".join(names), target)
    assert result.names == names
    assert rank_hit(True, result.names.index(N) + 1, 3) == (position == 3)


def test_unresolved_role_and_rank_remain_independent(target):
    for rival in (A, B):
        bad = dict(row(rival, 1), role="mentioned")
        result = read_products({"products": [bad, row(N, 2)]}, "Compare both.", target)
        assert result.evidence["entities"][0]["rank_issue"] == "invalid_product_rank"
        assert result.grade["rank_issue"] == "invalid_product_rank"
        assert result.grade["recommended"] is True
        assert "rank_bounds" not in result.grade
    duplicate = read_products({"products": [row(N, 1), row(B, 1)]}, "Compare both.", target)
    assert all(r["rank_issue"] == "duplicate_product_rank" for r in duplicate.evidence["entities"])
    gap = read_products({"products": [row(N, 2)]}, N, target)
    assert gap.evidence["entities"][0]["rank_issue"] == "nonconsecutive_product_ranks"


def test_unclear_keeps_its_actual_source(target):
    seller = dict(row(N), role="unclear", attributes={"manufacturer": None, "product": None})
    result = read_products({"products": [seller]}, "Which Neat model?", target)
    assert result.evidence["entities"][0]["quote"] == "Which Neat model?"
    assert result.evidence["entities"][0]["issue"] == "ambiguous_referent"
    bad = read_products({"products": [dict(row(N), source=23)]}, N, target)
    assert bad.evidence["entities"][0]["issue"] == "invalid_source_passage"
    assert bad.evidence["entities"][0]["quote"] == ""


def test_overlapping_manufacturer_aliases():
    from brao.vendors.match import VendorMatcher

    registry = EntitiesFile.model_validate(
        {
            "schema": {key: {"type": "string", "description": key} for key in ["maker", "model"]},
            "dictionaries": {"maker": {"one": ["First", "AC"], "two": ["Second", "AC"]}},
            "entities": {
                "desk": {"maker": "one", "model": ["Desk", "Shared"]},
                "camera": {"maker": "two", "model": ["Cam", "Shared"]},
            },
        }
    ).registry
    index = MentionTarget.from_vendor(registry.vendors[0], registry).entities
    for partial in ({}, {"maker": "AC"}, {"model": "Cam"}):
        assert index.resolve(partial) == ([], "missing_attributes")
    assert index.resolve({"maker": "AC", "model": "Cam"}) == (["camera"], None)
    assert index.resolve({"maker": "AC", "model": "Shared"}) == (
        ["camera", "desk"],
        "ambiguous_match",
    )
    matcher = VendorMatcher(registry)
    assert matcher.group_for("other:ac cam") is None
    assert matcher.field_value("camera", "maker", "AC") == "two"


def test_nullable_manufacturer_can_use_only_the_configured_product_field():
    data = YAML(typ="safe").load(REPO_ROOT / "skills/brao-study/assets/video-bars.yml")
    claim = dict(
        row(B, 1),
        name="MeetingBar A40",
        attributes={"manufacturer": None, "product": "MeetingBar A40"},
    )

    def assess(data, claim):
        reg = EntitiesFile.model_validate(data).registry
        t = MentionTarget.from_vendor(next(v for v in reg.vendors if v.id == "meetingbar_a40"), reg)
        return read_products({"products": [claim]}, "MeetingBar A40", t)

    assert assess(data, claim).issue == "missing_attributes"
    data["matching"] = {"fallback": ["product"]}
    resolved = assess(data, claim)
    assert resolved.names == [B]
    (trace,) = resolved.evidence["entities"]
    assert trace["match_method"] == "fallback"
    assert trace["match_fields"] == ["product"]
    assert trace["attributes"]["manufacturer"] is None
    assert trace["id"] == "meetingbar_a40"
    for manufacturer in ("Cisco", "Unknown"):
        wrong = dict(claim, attributes={**claim["attributes"], "manufacturer": manufacturer})
        assert assess(data, wrong).issue == "no_match"
    data["entities"]["other_a40"] = {"manufacturer": "cisco", "product": "MeetingBar A40"}
    both = assess(data, claim)
    assert both.issue == "ambiguous_match"
    assert both.evidence["entities"][0]["candidate_ids"] == ["meetingbar_a40", "other_a40"]
    assert assess(data, row(B, 1)).names == [B]


def test_missing_seller_attributes_preserve_saved_rival_but_do_not_infer_seller_absence(target):
    from brao.calibration.buyer_tree import saved_rivals

    answer = "A40 or Bar Gen 2"
    data = {
        "products": [
            row(B, 1),
            dict(row(N, 2), attributes={"product": "Bar Gen 2", "manufacturer": None}),
        ]
    }
    result = read_products(data, answer, target)
    assert result.names is result.grade is None
    assert result.evidence["role"] == "unclear"
    assert result.issue == "missing_attributes"
    assert [r["name"] for r in result.partial_rivals.confirmed] == [B]

    class Blobs:
        def available_text(self, key):
            return json.dumps(data) if key == "raw" else None

    attrs = {"extraction_response_blob": "raw", "mention_issue": result.mention_issue}
    assert saved_rivals(Blobs(), attrs, answer, target) == (None, result.partial_rivals)


def test_manual_review_preserves_competitors_in_both_audit_and_saved_answer():
    from types import SimpleNamespace

    from brao.calibration.mention_review import reviewed_observation
    from brao.calibration.order_snapshot import _saved_answer
    from brao.calibration.unresolved import entity_issues

    data = YAML(typ="safe").load(REPO_ROOT / "skills/brao-study/assets/video-bars.yml")
    data["matching"] = {"fallback": ["product"]}
    reg = EntitiesFile.model_validate(data).registry
    target = MentionTarget.from_vendor(next(v for v in reg.vendors if v.id == "neat_bar_2"), reg)
    seller = dict(row(N), role="unclear", attributes={"manufacturer": None, "product": None})
    rival = dict(row(B, 1), attributes={"manufacturer": None, "product": "MeetingBar A40"})
    unknown = row("Vela Max")
    text = "MeetingBar A40 and Vela Max"
    result = read_products({"products": [seller, rival, unknown]}, text, target)
    receipt = {
        "turns": [
            {
                "run_key": "one",
                "answer_blob": "sha",
                "mention": None,
                "mention_evidence": result.evidence,
            }
        ]
    }
    labels = {"one": {"answer_blob": "sha", "role": "absent", "quote": text, "reviewer": "buyer"}}

    def audit(obs):
        answer = _saved_answer(obs["turns"][0], {})
        node = {"answers": [{"run_key": "one", **answer}], "id": "a", "turn": 1}
        return entity_issues(SimpleNamespace(groups=[{"nodes": [node]}]))

    reviewed = reviewed_observation(receipt, labels)
    previous = audit(receipt)
    assert previous["by_reason"] == {"ambiguous_referent": 1, "no_match": 1}
    after = audit(reviewed)
    assert after["by_reason"] == {"no_match": 1}
    assert after["items"][0]["name"] == "Vela Max"
    assert after["items"][0]["quote"] == text
    assert after["fallback_matches"] == previous["fallback_matches"] == 1
    assert after["replies_without_entity_evidence"] == 0


def test_manual_entity_review_accepts_verbatim_short_forms_and_preserves_rank(tmp_path):
    from brao.calibration.mention_review import validate_review
    from brao.config.hashing import sha256_hex
    from brao.errors import ConfigError

    data = YAML(typ="safe").load(REPO_ROOT / "skills/brao-study/assets/video-bars.yml")
    data["matching"] = {"fallback": ["product"]}
    reg = EntitiesFile.model_validate(data).registry
    target = MentionTarget.from_vendor(
        next(v for v in reg.vendors if v.id == "meetingbar_a40"), reg
    )
    text = "MeetingBar A40 or A30."
    sha = sha256_hex(text)

    class Blobs:
        def available_text(self, key):
            return text if key == sha else None

    def validate(quote, role):
        label = {"run_key": "k", "answer_blob": sha, "role": role, "quote": quote}
        file = tmp_path / "review.json"
        file.write_text(
            json.dumps(
                {
                    "study": "s",
                    "stage": "enumerate",
                    "company": "meetingbar_a40",
                    "reviewer": "buyer",
                    "labels": [label],
                }
            )
        )
        return validate_review(
            file,
            "s",
            "enumerate",
            "meetingbar_a40",
            target,
            {"k": {"answer_blob": sha, "rank": None}},
            Blobs(),
        )

    assert validate("MeetingBar A40", "mentioned")["k"]["role"] == "mentioned"
    with pytest.raises(ConfigError, match="passage or rank"):
        validate("MeetingBar A50", "mentioned")
    with pytest.raises(ConfigError, match="passage or rank"):
        validate("MeetingBar A40", "recommended")
