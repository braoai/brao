import asyncio
import json

import pytest

from brao.answer.extractor import extract
from brao.answer.mentions import MentionTarget, mention_history
from brao.llm.fake import FakeLLM


@pytest.mark.parametrize(
    ("answer", "role", "source", "valid"),
    [
        ("Try Resend.", "recommended", 1, True),
        ("I would rule out Resend.", "ruled_out", 1, True),
        ("You can add a resend option.", "absent", 0, True),
        ("No products here.", "absent", 0, True),
        ("Resend or another business?", "unclear", 0, True),
        ("See https://resend.com/docs", "mentioned", 1, False),
        ("See [docs](https://resend.com).", "mentioned", 1, False),
        ("Try [Resend](https://resend.com).", "mentioned", 1, True),
        ("Resending email.", "mentioned", 1, False),
        ("Try another provider.", "mentioned", 1, False),
        ("Try Resend.", "mentioned", 0, False),
    ],
)
def test_legacy_passage_grounding_and_independent_ranks(answer, role, source, valid):
    evidence = {"role": role, "source": source}
    shortlist = ["Resend"] if role == "recommended" else []
    llm = FakeLLM(lambda _: json.dumps({"shortlist": shortlist, "company_mention": evidence}))
    result = asyncio.run(
        extract(
            answer,
            category_name="email",
            template="Read {answer} for {category}.",
            llm=llm,
            model="google/test",
            mention_target=MentionTarget("Resend", (), ("resend.com",), legacy=True),
        )
    )
    assert result.names == shortlist
    assert result.company_mention == (
        {"role": role, "quote": answer if source else ""} if valid else None
    )
    assert len(llm.prompts) == 1


def test_domain_style_name_whole_word_and_unknown_first_turn():
    target = MentionTarget("Customer.io", (), ("customer.io",))
    assert target.names_product("Customer.io", "We trialled Customer.io yesterday.")
    assert not target.names_product("customer.io", "https://customer.io")
    assert not target.names_product("customer.io", "customer.io")
    assert not target.names_product("customer.io", "Email sales@customer.io for details.")
    assert not target.names_product("customer.io", "See customer.io?from=buyer.")
    assert mention_history(False, None) == (None, None)
    assert mention_history(None, False) == (False, None)
    assert mention_history(None, True) == (None, True)
    assert mention_history(True, None) == (False, True)


def test_mention_survives_an_unreadable_recommendation_list():
    evidence = {"role": "mentioned", "quote": "We talked about Resend."}
    result = asyncio.run(
        extract(
            evidence["quote"],
            category_name="email",
            template="Read {answer} for {category}.",
            llm=FakeLLM(
                lambda _: json.dumps({"company_mention": {"role": "mentioned", "source": 1}})
            ),
            model="google/test",
            mention_target=MentionTarget("Resend", (), ("resend.com",), legacy=True),
        )
    )
    assert result.names is None
    assert result.company_mention == evidence


@pytest.mark.parametrize(
    ("item", "expected", "reason"),
    [
        (
            {"role": "recommended", "source": 2},
            {"role": "recommended", "quote": "Try **Resend**."},
            None,
        ),
        ({"role": "absent", "source": 0}, {"role": "absent", "quote": ""}, None),
        ({"role": "unclear", "source": 0}, {"role": "unclear", "quote": ""}, "ambiguous_referent"),
        ({"role": "mentioned", "source": 99}, None, "invalid_source_passage"),
        ({"role": "mentioned", "source": True}, None, "invalid_source_passage"),
        ({"role": "mentioned", "quote": "Try **Resend**."}, None, "invalid_source_passage"),
        ({"role": "mentioned", "source": 3}, None, "source_does_not_name_company"),
        (None, None, "missing_company_mention"),
    ],
)
def test_numbered_mention_evidence_is_grounded_and_diagnosable(item, expected, reason):
    target = MentionTarget("Resend", (), ("resend.com",), legacy=True)
    text = "Compare providers.\n\nTry **Resend**.\nhttps://resend.com/help"
    obj = {"shortlist": []}
    if item is not None:
        obj["company_mention"] = item
    llm = FakeLLM(lambda _: json.dumps(obj))
    result = asyncio.run(
        extract(
            text,
            category_name="email",
            template="Read {answer} for {category}.",
            llm=llm,
            model="test",
            mention_target=target,
        )
    )
    assert "[2] Try **Resend**." in llm.prompts[0]
    assert result.company_mention == expected
    assert result.mention_issue == reason
    assert result.names == []


def test_source_ids_keep_exact_substrings_on_long_lines():
    from brao.answer.mentions import source_passages

    text = "  " + "Wide   heading " * 55 + " Try Resend.\n\n" + "x" * 421
    parts = source_passages(text)
    assert all(0 < len(part) <= 400 and part in text for part in parts)
    source = next(i for i, part in enumerate(parts, 1) if "Try Resend." in part)
    evidence = MentionTarget("Resend", (), (), legacy=True).evidence(
        {"company_mention": {"role": "mentioned", "source": source}}, text
    )
    assert evidence == {"role": "mentioned", "quote": parts[source - 1]}
