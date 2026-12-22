"""One grounded product list feeds outcomes, rival selection and saved grades."""

import asyncio
import json
from dataclasses import replace

import pytest

from brao.answer.discovery import parse_discovery
from brao.answer.extractor import extract, extraction_prompt
from brao.answer.mentions import MentionTarget, mentioned
from brao.answer.products import PRODUCT_SCHEMA, read_products
from brao.calibration.rank_metrics import answer_hit
from brao.category.mentioned_competitors import MentionedComparison, RoutingReply
from brao.config.category import EntityRegistry, Vendor
from brao.llm.fake import FakeLLM
from brao.vendors.match import VendorMatcher


@pytest.fixture
def target():
    model = Vendor(id="neat2", name="Neat Bar Gen 2", aliases=["Neat Bar Gen2"])
    registry = EntityRegistry(
        vendors=[
            model,
            Vendor(id="plain", name="Neat Bar"),
            Vendor(id="pro", name="Neat Bar Pro"),
            Vendor(id="yealink", name="Yealink MeetingBar A40"),
        ]
    )
    return MentionTarget.from_vendor(model, registry)


def row(name, role="recommended", rank=1, source=1):
    return {"name": name, "role": role, "rank": rank, "source": source}


def parse(target, text, *rows):
    return read_products({"products": list(rows)}, text, target)


def test_all_eligible_passages_and_short_references_are_hints(target):
    answer = (
        "Neat Bar Pro has a different camera.\n"
        "I would try the Gen 2.\n"
        "That controller is the Neat Pad Gen 2.\n"
        "Neat Bar Gen2 and Neat Bar Gen 2.\n"
        "Try Neat Bar Gen 2.\n"
        "https://shop.example/Neat-Bar-Gen-2"
    )
    matches = target.index.scan(answer).candidates()
    assert matches[target.name] == {"full": [4, 5], "short": [2]}
    assert matches["Neat Bar Pro"] == {"full": [1], "short": []}
    assert "Neat Bar" not in matches
    assert target.names_product("the Gen 2", answer)
    assert not target.names_product("the Neat Pad Gen 2", answer)
    assert not target.names_product("Neat-Bar-Gen-2", answer)
    assert not target.names_product("try", answer)
    result = parse(target, answer, row(target.name, source=2))
    assert result.evidence == {"role": "recommended", "quote": "I would try the Gen 2."}
    assert result.names == [target.name]


@pytest.mark.parametrize(
    "text",
    [
        "Neat Bar Pro is my choice.",
        "I prefer Neat.",
        "Gen 2 in a room.",
        "The Neat Pad Gen 2 is a controller.",
        "Read [the docs](https://neat.no/neat-bar-gen-2).",
        "The Gen 2 price?\nNothing here.\nNothing here.\nNeat Bar Pro.",
    ],
)
def test_unrelated_product_or_unsupported_suffix_cannot_ground_a_rank(target, text):
    result = parse(target, text, row(target.name))
    assert result.names is result.evidence is None
    assert result.issue == "unverified_product_identity"


def test_repair_neutral_heading_but_never_cite_a_different_product(target):
    text = "My choice\nTrial Neat Bar Gen 2 on Monday."
    result = parse(target, text, row(target.name))
    assert result.evidence["quote"] == text.splitlines()[1]
    result = parse(target, "Pilot Neat Bar Pro.\nRule out Neat Bar Gen 2.", row(target.name))
    assert result.issue == "unverified_product_identity"
    assert result.names is None


@pytest.mark.parametrize("competitor", ["Bar Pro", "Yealink MeetingBar A30", "an alternative"])
def test_missing_source_cannot_move_a_preference_to_a_rejection(target, competitor):
    text = f"I would pilot {competitor}.\nRule out Neat Bar Gen 2."
    result = parse(target, text, row(target.name))
    assert result.evidence is result.grade is None
    assert result.issue == "unverified_product_identity"


def test_longer_overlapping_alias_controls_candidate_and_rank():
    first = Vendor(id="rally", name="Logitech Rally Bar")
    second = Vendor(id="rally2", name="Logitech Rally Bar 2", aliases=["Rally Bar Gen 2"])
    registry = EntityRegistry(vendors=[first, second])
    target = MentionTarget.from_vendor(second, registry)
    text = "Consider Logitech Rally Bar Gen 2."
    assert target.index.scan(text).exact == {second.name: [1]}
    assert parse(target, text, dict(row(second.name), vendor_id=second.id)).names == [second.name]
    assert parse(
        target, text, dict(row("Logitech Rally Bar Gen 2"), vendor_id=second.id)
    ).names == [second.name]
    kit = "Logitech Rally Bar Gen 2 + Tap"
    assert parse(target, f"Try **{kit}**.", dict(row(kit), vendor_id=second.id)).names == [
        second.name
    ]
    wrong = parse(MentionTarget.from_vendor(first, registry), text, row(first.name))
    assert wrong.issue == "unverified_product_identity"
    assert target.index.scan(text + " Skip Logitech Rally Bar.").exact == {
        second.name: [1],
        first.name: [1],
    }


@pytest.mark.parametrize("reverse", [True, False])
def test_one_name_cannot_introduce_a_shorter_rival_or_change_hits(target, reverse):
    rows = [row("Bar Gen 2"), row(target.name, rank=2)]
    if reverse:
        rows.reverse()
    result = parse(target, "Try Neat Bar Gen 2.", *rows)
    assert result.vendors is result.names is None
    assert result.grade["recommended"] is True
    assert result.grade["rank_bounds"] == [1, 2]
    assert answer_hit(result.grade, 1) is None
    assert answer_hit(result.grade, 3) is True


@pytest.mark.parametrize("model", ["Yealink MeetingBar A30", "Yealink MeetingBar A40"])
def test_short_model_number_requires_the_sourced_brand_and_unique_code(target, model):
    code = model.split()[-1]
    choices = (row(model, source=2), row(target.name, rank=2, source=3))
    template = f"Model: {model}.\nTry {{label}}.\nAlso try Neat Bar Gen 2."
    quote = f"Yealink {code}"
    good = parse(target, template.format(label=quote), *choices)
    assert good.names == [model, target.name]
    assert good.vendors[0]["quote"] == f"Try {quote}."
    for label in (code, f"Other {code}"):
        result = parse(target, template.format(label=label), *choices)
        assert result.grade["rank_bounds"] == [1, 2]
    conflict = parse(
        target,
        template.format(label=quote) + f"\nSkip Other {code}.",
        *choices,
        row(f"Other {code}", "ruled_out", 0, 4),
    )
    assert conflict.grade["rank_bounds"] == [1, 2]


def test_long_lines_do_not_split_or_conflate_siblings(target):
    answer = "x" * 388 + " Neat Bar Pro is my choice."
    matches = target.index.scan(answer)
    assert matches.exact == {"Neat Bar Pro": [2]}
    assert all(0 < len(line) <= 400 and line in answer for line in matches.lines)
    plain = MentionTarget.from_vendor(target.registry.vendors[1], target.registry)
    assert not plain.names_product("Neat Bar Pro", answer)


def test_shared_mention_alias_cannot_override_a_canonical_name():
    base = Vendor(id="a", name="Bar", mention_aliases=["device"])
    pro = Vendor(id="b", name="Bar Pro", mention_aliases=["Bar", "device"])
    target = MentionTarget.from_vendor(base, EntityRegistry(vendors=[base, pro]))
    assert set(target.index.scan("Try the device.").exact) == {"Bar", "Bar Pro"}
    assert parse(target, "Try Bar.", row("Bar")).names == ["Bar"]
    assert parse(target, "Try the device.", row("device")).issue == "unresolved_product_name"


def test_grounding_uses_one_schema_and_keeps_unregistered_models_distinct(target):
    answer = "I would test Yealink MeetingBar A30 and Neat Bar Gen2.\nRule out Neat Bar Pro."
    data = {
        "products": [
            row("Neat Bar Gen2", rank=2),
            row("Neat Bar Pro", "ruled_out", 0, 2),
            row("Yealink MeetingBar A30"),
        ]
    }
    llm = FakeLLM(lambda _: json.dumps(data))
    template = (
        'Return only JSON: {"shortlist": []}\nRead {answer} for {category}.\nConsider bars only.'
    )
    result = asyncio.run(
        extract(
            answer,
            category_name="rooms",
            template=template,
            llm=llm,
            model="openai/test",
            mention_target=target,
            discovery=True,
        )
    )
    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert '"shortlist"' not in prompt
    assert '"company_mention"' not in prompt
    assert "Consider bars only." in prompt
    assert json.dumps(PRODUCT_SCHEMA) in prompt
    assert "conditional pick" in prompt
    assert "unresolved condition" in prompt
    assert result.names == ["Yealink MeetingBar A30", target.name]
    matcher = VendorMatcher(target.registry, exact_names=True)
    assert not matcher.match_name(result.names[0]).known
    assert matcher.vendor_id(result.names[1]) == "neat2"
    assert result.company_mention == {"role": "recommended", "quote": answer.splitlines()[0]}
    assert result.company_mention == target.evidence(data, answer)
    assert result.vendor_observations == parse_discovery(result.response, answer, target)
    assert [r["name"] for r in result.vendor_observations] == [*result.names, "Neat Bar Pro"]
    assert mentioned(answer, "neat2", matcher, target, result.company_mention, recommended=True)
    assert (
        parse_discovery(json.dumps({"vendors": result.vendor_observations}), answer, saved=True)
        == result.vendor_observations
    )


@pytest.mark.parametrize(
    ("role", "source", "expected"),
    [("mentioned", 1, True), ("ruled_out", 1, True), ("absent", 0, False), ("unclear", 0, None)],
)
def test_non_endorsements_are_unranked_and_identity_is_contextual(role, source, expected):
    target = MentionTarget("Resend", (), ())
    answer = "A resend option is possible."
    result = parse(target, answer, row(target.name, role, 0, source))
    assert result.names == []
    matcher = VendorMatcher(EntityRegistry(vendors=[Vendor(id="resend", name="Resend")]))
    assert mentioned(answer, "resend", matcher, target, result.evidence) is expected
    assert mentioned(answer, "resend", matcher, target, None, recommended=True) is True


def test_unresolved_unranked_rival_does_not_invalidate_supported_seller(target):
    result = parse(
        target,
        "Try Neat Bar Gen 2. Also consider other options.",
        row(target.name),
        row("Example", "mentioned", 0),
    )
    assert result.names == [target.name]
    assert result.evidence["role"] == "recommended"
    assert result.vendors is None


def test_partial_pool_preserves_only_grounded_rivals_and_keeps_old_grader(target):
    answer = "Neat Bar Gen 2, Logitech Rally Bar and an unnamed option."
    rows = (row(target.name), row("Logitech Rally Bar", rank=2), row("Unverified", rank=3))
    result = parse(target, answer, *rows)
    assert result.vendors is result.names is None
    assert result.partial_rivals.confirmed == [
        {"name": "Logitech Rally Bar", "outcome": "recommended", "quote": answer}
    ]
    assert result.partial_rivals.unresolved == ("Unverified",)
    assert parse(target, answer, *reversed(rows)) == result
    assert parse_discovery(json.dumps({"products": rows}), answer, target) is None
    old = parse(replace(target, partial_rivals=False), answer, *rows)
    assert old.partial_rivals is None
    assert old.grade == result.grade


@pytest.mark.parametrize("reverse", [True, False])
def test_disputed_rival_and_conflicting_id_are_withheld_without_losing_others(target, reverse):
    rows = [
        row(target.name),
        row("Neat Bar Pro", "mentioned", 0),
        row("Neat Bar Pro", "ruled_out", 0),
        row("Yealink MeetingBar A40", rank=2),
        dict(row("Mystery", "mentioned", 0), vendor_id="yealink"),
        row("Logitech Rally Bar", "mentioned", 0),
    ]
    if reverse:
        rows.reverse()
    answer = "Neat Bar Gen 2, Neat Bar Pro, Yealink MeetingBar A40, Mystery, Logitech Rally Bar."
    partial = parse(target, answer, *rows).partial_rivals
    assert [r["name"] for r in partial.confirmed] == ["Logitech Rally Bar"]
    assert set(partial.unresolved) == {"Neat Bar Pro", "Mystery", "Yealink MeetingBar A40"}


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([], "missing_measured_product"),
        ([row("Neat Bar Gen 2"), row("Neat Bar Gen2")], "duplicate_or_empty_product"),
        ([row("Neat Bar Gen 2"), row("Neat Bar Pro")], "duplicate_product_rank"),
        ([row("Neat Bar Gen 2", rank=2)], "nonconsecutive_product_ranks"),
        ([row("Neat Bar Gen 2", rank=True)], "invalid_product_rank"),
        ([row("Neat Bar Gen 2", "mentioned", 1)], "invalid_product_rank"),
        ([row("Neat Bar Gen 2", "absent", 0, 1)], "unexpected_source_passage"),
        ([row("Neat Bar Gen 2", source=False)], "invalid_source_passage"),
    ],
)
def test_unusable_list_stays_unknown(target, rows, reason):
    result = parse(target, "Neat Bar Gen 2 and Neat Bar Pro", *rows)
    assert result.names is None
    assert result.issue == reason


def test_one_answer_format_including_discovery(target):
    args = ("Try Neat Bar Gen 2.", "Read {answer} for {category}.", "video bars", target)
    assert extraction_prompt(*args, discovery=True) == extraction_prompt(*args, discovery=False)


@pytest.mark.parametrize(
    ("position", "expected_rank", "bounds", "hits"),
    [
        (1, 1, None, [True, True, True]),
        (2, None, [1, 2], [None, True, True]),
        (3, None, [2, 3], [False, None, True]),
    ],
)
def test_unverified_competitor_affects_only_dependent_cutoffs(
    target, position, expected_rank, bounds, hits
):
    text = "Consider Neat Bar Gen 2, Neat Bar Pro and another kit."
    rival = row("Yealink MeetingBar A30", rank=2 if position == 1 else 1)
    rows = [
        rival,
        row(target.name, rank=position),
        row("Neat Bar Pro", rank=2 if position == 3 else 3),
    ]
    result = parse(target, text, *rows)
    assert result.names is result.vendors is None
    assert result.evidence == {"role": "recommended", "quote": text}
    assert result.mention_issue is None
    assert result.grade["competitor_issue"] == "unverified_product_identity"
    assert result.grade["recommended"] is True
    assert result.grade["rank"] == expected_rank
    assert result.grade.get("rank_bounds") == bounds
    assert [answer_hit(result.grade, k) for k in (1, 2, 3)] == hits
    assert parse(target, text, *reversed(rows)) == result
    previous = replace(target, whole_list=True)
    assert previous.design != target.design
    old = parse(previous, text, *rows)
    assert old.names is old.evidence is old.grade is None
    assert old.issue == "unverified_product_identity"


@pytest.mark.parametrize("role", ["mentioned", "ruled_out", "absent"])
def test_unverified_competitor_does_not_invent_recommendations(target, role):
    result = parse(
        target,
        "Neat Bar Gen 2",
        row("Missing rival"),
        row(target.name, role, 0, int(role != "absent")),
    )
    assert result.evidence["role"] == role
    assert result.grade["recommended"] is False
    assert answer_hit(result.grade, 1) is False
    assert result.grade.get("rank_bounds") is None


def test_competitor_eligibility_and_rank_are_separate(target):
    text = "Try Neat Bar Gen 2 and Neat Bar Pro."
    policy = MentionedComparison(target.name, "Compare {options}", 1, (), ())
    matcher = VendorMatcher(target.registry, exact_names=True)

    def closing(result, seller_seen=True):
        return policy.resolve(
            [RoutingReply(result.vendors, seller_seen, result.grade["recommended"])],
            matcher,
            seed=1,
            endpoint="choice",
            repeat=0,
            open_question="Open?",
        )

    tied = parse(target, text, row(target.name), row("Neat Bar Pro"))
    assert tied.grade["rank_issue"] == "duplicate_product_rank"
    assert tied.grade["recommended"] is True
    assert answer_hit(tied.grade, 1) is None
    assert set(closing(tied).options) == {target.name, "Neat Bar Pro"}
    unsupported = parse(target, text, row(target.name), row("Other", rank=2))
    assert closing(unsupported).kind == "unknown"
    assert closing(unsupported, seller_seen=False).kind == "open"


@pytest.mark.parametrize(
    "rivals",
    [
        [row("Neat Bar Pro", "mentioned", 0), row("Neat Bar Pro", "mentioned", 0, 2)],
        [row("Neat Bar Pro", rank=2), row("Other", rank=2)],
        [row("Neat Bar Pro", rank=3)],
    ],
)
def test_errors_after_a_verified_prefix_do_not_erase_first_place(target, rivals):
    text = "Neat Bar Gen 2 first. Also consider Neat Bar Pro and Other."
    result = parse(target, text, *rivals, row(target.name))
    assert result.grade["rank"] == 1
    assert answer_hit(result.grade, 1) is True


def test_frozen_whole_list_rejects_a_gap_even_after_the_seller(target):
    result = parse(
        replace(target, whole_list=True),
        "Neat Bar Gen 2 and Neat Bar Pro.",
        row(target.name),
        row("Neat Bar Pro", rank=3),
    )
    assert result.issue == "nonconsecutive_product_ranks"
    assert result.grade is result.names is result.evidence is None


def test_repaired_competitors_must_respect_the_original_rank_range(target):
    repaired = parse(
        target,
        "Try Neat Bar Pro or Neat Bar Gen 2.",
        row("Neat Bar Pro"),
        row(target.name, rank=2),
    )
    grade = {"recommended": True, "rank": None, "rank_bounds": [1, 2]}
    assert repaired.can_complete_pool(target.name, grade, "recommended")
    assert not repaired.can_complete_pool(target.name, grade, "mentioned")
    assert not repaired.can_complete_pool(
        target.name, dict(grade, rank_bounds=[3, 4]), "recommended"
    )


def test_grounding_cannot_repair_a_duplicate_or_ungrounded_seller(target):
    result = parse(
        target,
        "Neat Bar Gen 2",
        row("Other", rank=3),
        row(target.name),
        row("Neat Bar Gen2", rank=2),
    )
    assert result.evidence is result.grade is None
    assert result.mention_issue == "duplicate_or_empty_product"
    missing = parse(target, "Try Neat Bar Pro.", row("Neat Bar Pro"), row(target.name, rank=2))
    assert missing.evidence is missing.grade is None
    assert missing.mention_issue == "unverified_product_identity"


def test_identical_repeated_rows_are_collapsed_only_for_new_studies(target):
    a = dict(row(target.name), vendor_id="neat2")
    b = dict(row("Neat Bar Pro", rank=2), vendor_id="pro")
    rows = (a, b, dict(reversed(list(a.items()))), b)
    text = "Pilot Neat Bar Gen 2 and Neat Bar Pro."
    current = parse(target, text, *rows)
    assert current.names == [target.name, "Neat Bar Pro"]
    assert len(current.vendors) == 2
    for frozen in (replace(target, product_ids=False), replace(target, whole_list=True)):
        assert parse(frozen, text, *rows).issue == "duplicate_or_empty_product"


@pytest.mark.parametrize(
    "change",
    [
        {"role": "mentioned"},
        {"source": 2},
        {"rank": 2},
        {"rank": True},
        {"vendor_id": "pro"},
    ],
)
def test_disagreeing_product_rows_remain_unresolved(target, change):
    a = dict(row(target.name), vendor_id="neat2")
    result = parse(target, "Neat Bar Gen 2.\nNeat Bar Gen 2.", a, dict(a, **change))
    assert result.evidence is result.grade is None
    assert result.issue == "duplicate_or_empty_product"


@pytest.mark.parametrize(
    "name",
    [
        "Neat Bar Gen 2 with Neat Pad Gen 2",
        "Neat Bar Gen2 + Neat Pad Pro",
        "Neat Bar Gen 2+Pad",
        "Neat Bar Gen 2 WITH a controller",
    ],
)
@pytest.mark.parametrize("fields", [{}, {"vendor_id": "neat2"}])
def test_kit_normalizes_to_one_registered_product(target, name, fields):
    text = f"Try Yealink MeetingBar A40 and {name}."
    rows = (row("Yealink MeetingBar A40"), dict(row(name, rank=2), **fields))
    product = parse(target, text, *rows)
    assert product.names == ["Yealink MeetingBar A40", target.name]
    assert product.evidence == {"role": "recommended", "quote": text}
    assert product.vendors[1]["name"] == target.name
    assert (
        parse(replace(target, product_ids=False), text, *rows).issue == "missing_measured_product"
    )


@pytest.mark.parametrize(
    ("name", "vendor_id"),
    [
        ("Neat Bar Pro + Neat Pad Gen 2", "neat2"),
        ("Neat Bar Gen 2 + Neat Bar Pro", "neat2"),
        ("Neat Bar Gen 2 or Neat Bar Pro", "neat2"),
        ("Neat Bar Gen 2 Pro with a remote", "neat2"),
        ("Neat Pad Gen 2", "neat2"),
        ("Neat Bar Gen 2", "unlisted"),
        ("Neat Bar Gen 2", "pro"),
    ],
)
def test_id_alone_cannot_override_a_conflict_or_invent_a_product(target, name, vendor_id):
    result = parse(target, f"Try {name}.", dict(row(name), vendor_id=vendor_id))
    assert result.grade is result.names is result.evidence is None


def test_kit_requires_evidence_in_the_cited_passage(target):
    text = "Pilot Neat Bar Pro + Neat Pad Gen 2.\nSkip Neat Bar Gen 2 with Neat Pad."
    product = parse(target, text, row("Neat Bar Gen 2 with Neat Pad"))
    assert product.issue == "unverified_product_identity"
    product = parse(
        target, text, row("Neat Bar Pro + Neat Pad Gen 2"), row(target.name, "ruled_out", 0, 2)
    )
    assert product.names == ["Neat Bar Pro"]
    assert product.evidence["role"] == "ruled_out"


@pytest.mark.parametrize("reverse", [False, True])
def test_one_occurrence_cannot_support_a_kit_and_a_standalone_rank(target, reverse):
    kit = "Neat Bar Gen 2 + Neat Pad"
    rows = [dict(row(target.name), vendor_id="neat2"), row(kit, rank=2)]
    if reverse:
        rows.reverse()
    result = parse(target, f"Try {kit}.", *rows)
    assert result.vendors is result.names is None
    assert result.issue == "duplicate_or_empty_product"
    frozen = parse(replace(target, strict_sources=False), f"Try {kit}.", *rows)
    assert frozen.names == [target.name, kit]


def test_separate_verdicts_can_share_a_passage(target):
    kit = "Neat Bar Pro + Shure Complete Room Bundle"
    text = f"Avoid {kit}. Order the standalone Neat Bar Pro instead. Consider Neat Bar Gen 2."
    result = parse(
        target, text, row("Neat Bar Pro"), row(kit, "ruled_out", 0), row(target.name, rank=2)
    )
    assert result.names == ["Neat Bar Pro", target.name]
    assert result.vendors[-1]["outcome"] == "ruled_out"


@pytest.mark.parametrize(
    ("text", "raw"),
    [
        ("Neat Bar Gen 2 / Yealink MeetingBar A30", "Neat Bar Gen 2 + Yealink MeetingBar A30"),
        ("Neat Bar Gen 2. Neat Pad", "Neat Bar Gen 2 + Neat Pad"),
        ("Neat Bar Gen 2 with Bar Pro", "Neat Bar Gen 2 with Bar Pro"),
    ],
)
def test_a_comparison_or_separate_phrases_cannot_become_a_kit(target, text, raw):
    result = parse(target, f"Compare {text}.", dict(row(raw), vendor_id="neat2"))
    assert result.evidence is result.names is None
    assert result.mention_issue in ("unverified_product_identity", "multiple_products_in_row")


def test_slash_inside_accessory_is_not_a_comparison(target):
    kit = "Neat Bar Gen 2 with USB-C/HDMI adapter"
    assert parse(target, f"Try {kit}.", row(kit)).names == [target.name]


def test_product_id_mismatch_for_a_competitor_preserves_the_seller(target):
    product = parse(
        target,
        "Try Neat Bar Pro and Neat Bar Gen 2.",
        dict(row("Neat Bar Pro"), vendor_id="wrong"),
        dict(row(target.name, rank=2), vendor_id="neat2"),
    )
    assert product.grade["competitor_issue"] == "conflicting_product_id"
    assert product.grade["rank_bounds"] == [1, 2]


@pytest.mark.parametrize("reverse", [True, False])
def test_standalone_and_separately_graded_kit_retain_their_own_roles(target, reverse):
    kit = "Neat Bar Pro + Audio Bundle"
    text = f"Try Neat Bar Pro then Neat Bar Gen 2.\nSkip {kit}."
    rows = [row("Neat Bar Pro"), row(target.name, rank=2), row(kit, "ruled_out", 0, 2)]
    if reverse:
        rows.reverse()
    result = parse(target, text, *rows)
    assert result.names == ["Neat Bar Pro", target.name]
    assert result.grade is None
    assert result.vendors[-1] == {
        "name": kit,
        "outcome": "ruled_out",
        "quote": text.splitlines()[1],
    }


def test_end_to_end_kit_deduplication_and_unknown_group_closing(target):
    from brao.config.briefs import ComparisonConditions

    registry = EntityRegistry.model_validate(
        {
            "groups": {"neat": {"aliases": ["Neat"]}},
            "vendors": [target.registry.vendors[0].model_copy(update={"group": "neat"})],
        }
    )
    target = MentionTarget.from_vendor(registry.vendors[0], registry)
    kit = "Neat Bar Gen 2 with Neat Pad Gen 2"
    text = f"Pilot {kit}. Also consider Neat Bar Ultra."
    main = dict(row(kit), vendor_id="neat2")
    response = {"products": [main, dict(row("Neat Bar Ultra", "mentioned", 0), vendor_id=""), main]}

    class Structured(FakeLLM):
        async def complete_json(self, prompt, *, schema, **options):
            assert schema == PRODUCT_SCHEMA
            return await self.complete(prompt, **options)

    model = Structured(lambda _: json.dumps(response))
    result = asyncio.run(
        extract(
            text,
            category_name="video bars",
            template="Read {answer} for {category}.",
            llm=model,
            model="openai/test",
            discovery=True,
            mention_target=target,
        )
    )
    assert len(model.prompts) == 1
    assert result.names == [target.name]
    assert result.company_mention == {"role": "recommended", "quote": text}
    assert len(result.vendor_observations) == 2
    assert json.loads(result.response) == response
    policy = MentionedComparison(
        target.name,
        "Choose {options}?",
        1,
        (),
        (),
        conditions=ComparisonConditions.model_validate({"alternatives": {"groups": "other"}}),
    )
    ending = policy.resolve(
        [RoutingReply(result.vendor_observations, True, True)],
        VendorMatcher(registry, exact_names=True),
        seed=3,
        endpoint="test",
        repeat=0,
        open_question="Pick?",
    )
    assert ending.kind == "open"
    assert ending.conditions[-1]["excluded"] == [
        {"name": "Neat Bar Ultra", "group": "neat", "reason": "same_group"}
    ]


def test_extractor_gets_registry_ids_only_for_candidates_and_target(target):
    args = ("Try Neat Bar Pro.", "Read {answer} for {category}.", "video bars")
    prompt = extraction_prompt(*args, target, discovery=True)
    assert '"vendor_ids": {"Neat Bar Gen 2": "neat2", "Neat Bar Pro": "pro"}' in prompt
    assert '"yealink"' not in prompt
    assert "vendor_id" in target.product_schema["properties"]["products"]["items"]["required"]
    prior = replace(target, product_ids=False)
    old_prompt = extraction_prompt(*args, prior, discovery=True)
    assert "vendor_id" not in old_prompt
    assert prior.design != target.design
