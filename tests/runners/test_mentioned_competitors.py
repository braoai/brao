from dataclasses import replace

import pytest
from pydantic import ValidationError

from brao.answer.mentions import MentionTarget
from brao.answer.products import PartialRivals
from brao.calibration.brief_study import load_briefs
from brao.calibration.buyer_tree import Reply
from brao.category.dialogues import compile_dialogues, mentioned_design
from brao.category.mentioned_competitors import Ending, MentionedComparison, RoutingReply
from brao.config.briefs import ComparisonConditions, CompetitorBranch
from brao.config.category import EntityRegistry, Vendor
from brao.vendors.match import VendorMatcher, registry_hash


def test_graybox_checks_the_options_in_the_actual_question():
    from types import SimpleNamespace

    from brao.calibration.graybox import Replay

    registry = EntityRegistry(vendors=[Vendor(id="seller", name="Seller")])
    replay = SimpleNamespace(company="seller", matcher=VendorMatcher(registry))
    policy = MentionedComparison("Seller", "Pick {options}", 1, (), ())
    supported = [{"name": "Rival", "outcome": "recommended"}]
    reply = RoutingReply(None, True, True, PartialRivals(supported, ("Unclear",)))
    turn = SimpleNamespace(
        question="Pick one", run_key="key", ending={"kind": "named", "options": ["Seller", "Rival"]}
    )
    assert Replay.grounded(replay, policy, turn, [reply], 0) is True
    turn.ending["options"] = ["Seller", "Unclear"]
    assert Replay.grounded(replay, policy, turn, [reply], 0) is None
    assert Replay.grounded(replay, policy, turn, [RoutingReply(supported, True, True)], 0) is False
    replay.matcher = VendorMatcher(registry, exact_names=True)
    policy = replace(policy, aliases=(("acme meetingbar", "Acme Meeting Bar"),))
    turn.ending["options"] = ["Seller", "Acme MeetingBar"]
    rival = RoutingReply([{"name": "Acme Meeting Bar", "outcome": "mentioned"}], True, False)
    assert Replay.grounded(replay, policy, turn, [rival], 0) is True


def test_minimum_and_pool_completeness_are_independent():
    registry = EntityRegistry(
        vendors=[
            Vendor(id="seller", name="Seller", group="one"),
            Vendor(id="sibling", name="Sibling", group="one"),
            Vendor(id="rival", name="Rival", group="two", aliases=["R"]),
        ]
    )
    matcher = VendorMatcher(registry)

    def role(name, status="mentioned"):
        return {"name": name, "outcome": status}

    def resolve(*steps, minimum=1, status="mentioned", require=None):
        conditions = ComparisonConditions.model_validate(
            {
                "alternatives": {"min": minimum, "status": status, "groups": "other"},
                "vendors": require or {},
            }
        )
        policy = MentionedComparison("Seller", "Pick {options}", 2, ("Missing",), (), conditions)
        return policy.resolve(
            list(steps), matcher, seed=2, endpoint="test", repeat=1, open_question="Open?"
        )

    partial = RoutingReply(
        None,
        True,
        False,
        PartialRivals([role("Sibling", "recommended"), role("Rival")], ("Missing",)),
    )
    first = resolve(partial, require={"R": "mentioned"})
    assert first.kind == "named"
    assert set(first.options) == {"Seller", "Rival"}
    check = first.conditions[-1]
    assert check["met"] is True
    assert check["pool_complete"] is False
    assert check["incomplete_turns"] == [1]
    assert resolve(partial, minimum=2).kind == "unknown"
    assert resolve(partial, status="recommended").kind == "unknown"
    assert resolve(partial, require={"Missing": "mentioned"}).kind == "unknown"
    assert resolve(replace(partial, company_mentioned=False)).kind == "open"
    complete = RoutingReply([role("Rival", "recommended")], False, False)
    assert resolve(partial, complete, status="recommended").kind == "named"
    assert resolve(complete, partial, status="recommended").kind == "named"
    assert (
        resolve(complete, replace(partial, partial_rivals=PartialRivals([], ("R",)))).kind
        == "unknown"
    )
    assert resolve(partial, RoutingReply([role("R", "ruled_out")], False, False)).kind == "unknown"
    known_empty = resolve(RoutingReply([], True, True))
    assert known_empty.kind == "open"
    assert known_empty.conditions[-1]["pool_complete"] is True
    assert known_empty.conditions[-1]["met"] is False


@pytest.mark.parametrize(
    ("groups", "eligible", "reasons"),
    [
        ("any", ["Mini", "A40", "Y", "X"], []),
        ("other", ["A40", "Y", "X"], ["same_group"]),
        ("same", ["Mini"], ["different_group", "unknown_group", "unknown_group"]),
        (["yealink"], ["A40"], ["group_not_listed", "unknown_group", "unknown_group"]),
        (["yealink", "logitech"], ["Mini", "A40"], ["unknown_group", "unknown_group"]),
    ],
)
def test_group_gate_before_min_priority_and_draw(groups, eligible, reasons):
    registry = EntityRegistry(
        vendors=[
            Vendor(id="rally", name="Rally Bar", group="logitech"),
            Vendor(id="mini", name="Rally Bar Mini", group="logitech", aliases=["Mini"]),
            Vendor(id="a40", name="MeetingBar A40", group="yealink", aliases=["A40"]),
            Vendor(id="y", name="Y"),
        ]
    )
    matcher = VendorMatcher(registry)
    branch = CompetitorBranch.model_validate(
        {
            "selection": "mentioned",
            "conditions": {"alternatives": {"groups": groups}},
            "max_options": 2,
            "priority": ["Rally Bar Mini", "MeetingBar A40"],
            "question": "Choose from {options}?",
        }
    )
    policy = MentionedComparison.from_branch(branch, "Rally Bar", (), ())
    names = ["Rally Bar", "Mini", "A40", "Y", "X"]
    reply = RoutingReply([{"name": name, "outcome": "mentioned"} for name in names], True, False)

    def resolve(rules, turns):
        return rules.resolve(
            turns, matcher, seed=2, endpoint="test", repeat=1, open_question="Choose?"
        )

    ending = resolve(policy, [reply])
    assert list(ending.eligible) == eligible
    assert set(ending.options) == {"Rally Bar", eligible[0]}
    check = ending.conditions[-1]
    assert check["observed"] == eligible
    assert [item["reason"] for item in check.get("excluded", [])] == reasons
    assert check.get("ungrouped", []) == (["Y", "X"] if groups == "other" else [])
    assert Ending.from_record(ending.record()) == ending
    assert policy.snapshot()["conditions"]["alternatives"].get("groups", "any") == groups
    if groups == "other":
        mini = RoutingReply([{"name": "Mini", "outcome": "recommended"}], True, True)
        assert resolve(policy, [mini]).kind == "open"
        assert resolve(replace(policy, fallback="stop"), [mini]).kind == "stop"
        assert resolve(policy, [mini, RoutingReply(None, None, None)]).kind == "unknown"
        strict = ComparisonConditions.model_validate(
            {"alternatives": {"groups": "other", "status": "recommended"}}
        )
        assert resolve(replace(policy, conditions=strict), [reply, mini]).kind == "open"


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize(
    ("groups", "eligible"),
    [
        ("other", ["Logi Room Mini", "Neatly", "Other with Neat Pad"]),
        ("same", ["Neat Bar Ultra"]),
        (["logitech"], ["Logi Room Mini"]),
        ("any", ["Neat Bar Ultra", "Logi Room Mini", "Neatly", "Other with Neat Pad"]),
    ],
)
def test_group_aliases_preserve_unregistered_identities_and_filter_closings(
    exact, groups, eligible
):
    registry = EntityRegistry.model_validate(
        {
            "groups": {
                "neat": {"aliases": ["Neat"]},
                "logitech": {"aliases": ["Logi", "Logitech"]},
            },
            "vendors": [
                {"id": "gen2", "name": "Neat Bar Gen 2", "group": "neat"},
                {"id": "bar", "name": "Neat Bar", "group": "neat"},
            ],
        }
    )
    matcher = VendorMatcher(registry, exact_names=exact)
    assert matcher.vendor_id("Neat Bar Ultra") == "other:neat bar ultra"
    assert matcher.group_for("other:neat bar ultra") == "neat"
    policy = MentionedComparison(
        "Neat Bar Gen 2",
        "Pick {options}",
        1,
        (),
        (),
        conditions=ComparisonConditions.model_validate({"alternatives": {"groups": groups}}),
    )
    names = ["Neat Bar Ultra", "Logi Room Mini", "Neatly", "Other with Neat Pad"]
    reply = RoutingReply([{"name": name, "outcome": "mentioned"} for name in names], True, False)
    ending = policy.resolve(
        [reply], matcher, seed=1, endpoint="test", repeat=0, open_question="Pick?"
    )
    assert list(ending.eligible) == eligible
    if groups != "any":
        assert ending.conditions[-1]["inferred_groups"] == [
            {"name": "Neat Bar Ultra", "group": "neat"},
            {"name": "Logi Room Mini", "group": "logitech"},
        ]
    assert Ending.from_record(ending.record()) == ending
    if groups == "other":
        assert ending.conditions[-1]["ungrouped"] == ["Neatly", "Other with Neat Pad"]
        only_sibling = RoutingReply([{"name": names[0], "outcome": "recommended"}], True, True)
        assert (
            policy.resolve(
                [only_sibling], matcher, seed=1, endpoint="test", repeat=0, open_question="Pick?"
            ).kind
            == "open"
        )


@pytest.mark.parametrize("exact", [True, False])
def test_shorter_competitor_alias_preserves_observed_brand_across_turns(exact):
    registry = EntityRegistry.model_validate(
        {
            "groups": {"neat": {"aliases": ["Neat"]}},
            "vendors": [{"id": "bar", "name": "Neat Bar Gen 2", "group": "neat"}],
        }
    )
    matcher = VendorMatcher(registry, exact_names=exact)
    policy = MentionedComparison(
        "Neat Bar Gen 2",
        "Choose {options}?",
        1,
        (),
        (("neat bar ultra", "Bar Ultra"),),
        conditions=ComparisonConditions.model_validate({"alternatives": {"groups": "other"}}),
    )
    replies = [
        RoutingReply([{"name": name, "outcome": "mentioned"}], True, False)
        for name in ("Neat Bar Ultra", "Bar Ultra")
    ]
    for stop in (1, 2):
        ending = policy.resolve(
            replies[:stop], matcher, seed=1, endpoint="test", repeat=0, open_question="Pick?"
        )
        assert ending.kind == "open"
        check = ending.conditions[-1]
        assert check["excluded"][0]["reason"] == "same_group"
        assert check["inferred_groups"][0]["group"] == "neat"
        assert not check["ungrouped"]


def test_explicit_member_beats_longest_normalized_group_prefix():
    registry = EntityRegistry.model_validate(
        {
            "groups": {"acme": {"aliases": ["ACME"]}, "pro": {"aliases": ["Acme Pro"]}},
            "vendors": [{"id": "bar", "name": "Acme Pro Bar", "group": "custom"}],
        }
    )
    matcher = VendorMatcher(registry, exact_names=True)
    assert matcher.group_for(matcher.vendor_id("Acme Pro Bar")) == "custom"
    assert matcher.group_for(matcher.vendor_id("ACME-Pro KIT")) == "pro"
    assert matcher.group_for(matcher.vendor_id("Acme Professional")) == "acme"
    assert matcher.group_for(matcher.vendor_id("New ACME")) is None
    assert registry_hash(registry) != registry_hash(EntityRegistry(vendors=registry.vendors))


def test_group_settings_freeze_without_changing_ungrouped_studies():
    from brao.config.hashing import canonical_json, sha256_hex

    vendor = Vendor(id="mini", name="Mini")
    plain = EntityRegistry(vendors=[vendor])
    grouped = EntityRegistry(vendors=[vendor.model_copy(update={"group": "logitech"})])
    # Freeze the original fields explicitly. Serializing today's Vendor would
    # inadvertently add the new attributes map to the expected legacy digest.
    original = {
        "id": "mini",
        "name": "Mini",
        "aliases": [],
        "mention_aliases": None,
        "domains": [],
        "url_patterns": [],
    }
    assert registry_hash(plain) == sha256_hex(canonical_json({"vendors": [original]}))
    assert registry_hash(grouped) != registry_hash(plain)
    assert ComparisonConditions().model_dump()["alternatives"] == {"min": 1, "status": "mentioned"}


def test_priority_random_fill_aliases_updates_and_missing_evidence(kit):
    _, study = load_briefs(kit.parent / "analytics" / "study.yml")
    matcher = VendorMatcher(study.pack.vendors)
    policy = MentionedComparison(
        "Splunk Enterprise Security",
        "Demo from {options}?",
        2,
        ("Conexiom", "Canals"),
        (("canals ai", "Canals"),),
    )

    def resolve(*turns, repeat=0, rules=policy):
        earlier = [
            RoutingReply(
                t,
                None if t is None else any(r["name"] == "Splunk" for r in t),
                None
                if t is None
                else any(r["name"] == "Splunk" and r["outcome"] == "recommended" for r in t),
            )
            for t in turns
        ]
        return rules.resolve(
            earlier,
            matcher,
            seed=17,
            endpoint="one/region/3",
            repeat=repeat,
            open_question="Which product do you recommend?",
        )

    def role(name, outcome="mentioned"):
        return {"name": name, "outcome": outcome}

    opening = [role("Canals AI"), role("FreshCo", "recommended"), role("OtherCo"), role("Splunk")]
    first = resolve(opening, [role("Conexiom")])
    assert set(first.options) == {"Splunk Enterprise Security", "Conexiom", "Canals AI"}
    assert first == resolve(opening, [role("Conexiom")])
    assert "Splunk" not in first.eligible
    assert len({resolve(opening, [role("Conexiom")], repeat=i).options for i in range(12)}) > 1
    fills = {option for i in range(16) for option in resolve(opening, repeat=i).options}
    assert fills == {"Splunk Enterprise Security", "Canals AI", "FreshCo", "OtherCo"}
    assert set(resolve(opening, [role("Canals", "ruled_out")]).options) == {
        "Splunk Enterprise Security",
        "FreshCo",
        "OtherCo",
    }
    assert resolve([role("Canals AI")], [role("Canals")]).eligible == ("Canals",)
    assert resolve([role("Canals AI")], [role("Canals", "ruled_out")]).kind == "open"
    assert resolve([role("Splunk")]).kind == "open"
    assert resolve([], []).question == "Which product do you recommend?"
    assert resolve(opening, None).kind == "unknown"
    assert resolve(None, []).question is None
    no_seller = resolve([role("Canals"), role("Conexiom")])
    assert no_seller.kind == "open"
    assert [(c["subject"], c["met"]) for c in no_seller.conditions] == [
        ("company", False),
        ("alternatives", True),
    ]
    assert no_seller.conditions[1]["observed"] == ["Canals", "Conexiom"]
    assert first.conditions[0]["turns"] == [1]
    assert Ending.from_record(first.record()) == first
    strict = replace(
        policy,
        conditions=ComparisonConditions.model_validate(
            {
                "company": "recommended",
                "alternatives": {"min": 1, "status": "recommended"},
                "vendors": {"Canals": "mentioned"},
            }
        ),
    )
    assert resolve(opening, rules=strict).kind == "open"
    approved = resolve(opening, [role("Splunk", "recommended")], rules=strict)
    assert set(approved.options) == {"Splunk Enterprise Security", "FreshCo"}
    assert all(c["met"] is True for c in approved.conditions)
    assert approved.conditions[0]["turns"] == [2]
    assert (
        resolve(
            opening, [role("FreshCo", "ruled_out"), role("Splunk", "recommended")], rules=strict
        ).kind
        == "open"
    )
    unknown = resolve(opening, None)
    assert [c["met"] for c in unknown.conditions] == [True, None]


@pytest.mark.parametrize(
    "fields",
    [
        {"count": 2},
        {"max_options": 1},
        {"conditions": {"company": "absent"}},
        {"conditions": {"alternatives": {"min": True}}},
        {"conditions": {"alternatives": {"groups": "all"}}},
        {"conditions": {"alternatives": {"groups": []}}},
        {"conditions": {"alternatives": {"groups": ["poly", "poly"]}}},
        {"priority": ["Mailgun", "Mailgun"]},
    ],
)
def test_invalid_comparison_rules(fields):
    with pytest.raises(ValidationError):
        CompetitorBranch.model_validate(
            {"selection": "mentioned", "question": "Compare {options}?", **fields}
        )


def test_contextual_seller_gate_uses_only_prior_company_classification(kit):
    _, study = load_briefs(kit.parent / "analytics" / "study.yml")
    study = replace(study, mention_target=MentionTarget("Resend", (), ()))
    matcher = VendorMatcher(study.pack.vendors)
    seller = matcher.vendor_id("Resend")
    policy = MentionedComparison("Resend", "Choose from {options}?", 2, (), ())
    options = [{"name": "SendGrid", "outcome": "recommended"}]

    def decide(text, evidence):
        reply = Reply(None, text, (), options, evidence)
        return policy.resolve(
            [reply.for_routing(seller, matcher, study)],
            matcher,
            seed=1,
            endpoint="s",
            repeat=0,
            open_question="Who fits?",
        )

    assert decide("SendGrid has a resend option.", {"role": "absent", "quote": ""}).kind == "open"
    assert decide("Try SendGrid.", None).kind == "unknown"
    rejection = decide(
        "Resend does not fit. Try SendGrid.", {"role": "ruled_out", "quote": "Resend does not fit."}
    )
    assert rejection.kind == "named"
    assert rejection.conditions[0]["turns"] == [1]


def test_generated_comparison_records_conditions_and_explicit_priority(kit):
    cfg, _ = load_briefs(kit.parent / "analytics" / "study.yml")
    branch = CompetitorBranch(
        selection="mentioned",
        question="Choose from {options}?",
        max_options=3,
        priority=["Canals"],
    )
    brief = cfg.panel().model_copy(update={"competitor_branch": branch})
    turns = compile_dialogues([brief], ("Other",), company="Splunk")
    policy = mentioned_design(turns)["mentioned_comparisons"][brief.id]
    assert policy["method"] == "mentioned-competitors-v2"
    assert policy["conditions"] == ComparisonConditions().model_dump()
    assert policy["count"] == 2
    assert policy["priority"] == ["Canals"]


def test_large_closing_checks_survive_resume():
    import asyncio

    from brao.errors import ConfigError
    from brao.storage.ledger import clean_attributes

    class Storage:
        async def blob(self, data, media_type):
            self.payload = data
            return "a" * 64

        def available_text(self, digest):
            assert digest == "a" * 64
            return self.payload

        async def event(self, event, **kwargs):
            assert event == "buyer.ending"
            self.record = clean_attributes(kwargs)

    store = Storage()
    outcome = Ending("named", "Pick one?", conditions=({"field_checks": ["Проверка"] * 500},))
    asyncio.run(outcome.save(store))
    assert "ending_blob" in store.record
    assert Ending.from_record(store.record, store) == outcome
    store.payload = None
    with pytest.raises(ConfigError, match="missing closing"):
        Ending.from_record(store.record, store)
