"""Ground the complete numeric phrase in a reply or document, before grading."""

from decimal import Decimal

import pytest
from pydantic import TypeAdapter

from brao.answer import verification as v
from brao.calibration.answer_verification import VerificationPlan
from brao.config.normalization import UnresolvedValue, normalized
from brao.config.verification import FieldCheck, RecordRule, VerificationRule
from tests.answer.test_fact_records import LIMIT, claim, observe, part
from tests.answer.test_verification import PRICE, QUANTITY, SOURCE, label
from tests.answer.test_verification import claim as amount_claim


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("30 million", 30_000_000),
        ("1.5 billion", 1_500_000_000),
        ("50 thousand", 50_000),
        ("30 млн", 30_000_000),
        ("1,5 миллиона", 1_500_000),
        ("30,000,000", 30_000_000),
        ("3.5 MILLION", 3_500_000),
        ("1,500 million", 1_500_000_000),
        ("1,500 миллиона", 1_500_000),
        ("2\u202fмлрд", 2_000_000_000),  # noqa: RUF001
        ("30\u00a0миллионов", 30_000_000),  # noqa: RUF001
        ("1 тысяча", 1000),
        ("5 тысяч", 5000),
        ("1,5 тыс.", 1500),
        ("1,25 трлн", 1_250_000_000_000),
        ("30 000 000", 30_000_000),
        ("\u22121.5 million", -1_500_000),
        ("2e4", 20_000),
    ],
)
def test_complete_expressions(phrase, expected):
    assert normalized(phrase, "integer") == expected
    rule = RecordRule.model_validate(
        {
            **LIMIT,
            "schema": {"items": {"type": "integer"}},
            "by": [],
            "expected": {"items": expected},
        }
    )
    text = f"Vendor supports {phrase} items."
    for raw in (expected, phrase):
        grade = v.grade(rule, observe(text, claim(items=part(raw, phrase)), rule=rule))
        assert grade["status"] == "match"
        assert grade["claims"][0]["fields"]["items"]["quote"] == phrase


def test_decimal_scale_retains_all_significant_digits():
    assert normalized("1.234567890123456789012345678901234 million", "number") == Decimal(
        "1234567.890123456789012345678901234"
    )


@pytest.mark.parametrize(
    ("value", "quote"), [(30, "30"), (30, "30 million"), ("30", "30"), (30_000_000, "30")]
)
def test_no_clipped_number_in_record_or_single_field(value, quote):
    text = "Vendor supports 30 million items."
    with pytest.raises(ValueError, match="extracted number"):
        observe(text, claim(regime=None, value=part(value, quote)))
    with pytest.raises(ValueError, match="extracted number"):
        field(text, value, quote)


def field(text, value, quote, *, kind="number"):
    cfg = FieldCheck.model_validate(
        {
            "type": "factual",
            "field": "limit",
            "expected": {"type": kind, "const": 30_000_000},
            "source": SOURCE,
        }
    )
    assertion = {
        "scope": "applies",
        "subject": part("Vendor"),
        "form": "exact",
        "value": value,
        "evidence": {"ref": "answer", "quote": quote},
    }
    data = v.grounded(
        {"claims": [assertion]},
        v.locations(text, []),
        ["Vendor"],
        module="field",
        request=VerificationPlan.claim_request(cfg, "limit"),
    )
    return v.grade(cfg, data)


@pytest.mark.parametrize("kind", ["integer", "number"])
def test_independent_numeric_field(kind):
    assert field("Vendor: 30 million", 30_000_000, "30 million", kind=kind)["status"] == "match"
    assert field("Vendor: 30 млн", "30 млн", "30 млн", kind=kind)["status"] == "match"
    assert field("Vendor: 20 million", 20_000_000, "20 million", kind=kind)["status"] == "mismatch"
    with pytest.raises(ValueError, match="extracted number"):
        field("Vendor: 30 million items. Elsewhere 30.", 30, "Vendor: 30", kind=kind)


def test_table_cell_keeps_scale_and_headers():
    text = "|Product|Limit|\n|---|---|\n|Vendor|30 million|\n|Rival|30|"
    c = claim(regime=None, value=part(30_000_000, "30 million", "table:1:2:2"))
    c["subject"] = part("Vendor", ref="table:1:2:1")
    receipt = observe(text, c)
    assert receipt["claims"][0]["fields"]["value"]["headers"][0]["quote"] == "Limit"
    c["fields"]["value"] = part(30, "30", "table:1:2:2")
    with pytest.raises(ValueError, match="extracted number"):
        observe(text, c)


def amount(rule, text, value, quote, *, per=None, document=False):
    cfg = TypeAdapter(VerificationRule).validate_python(rule)
    c = amount_claim()
    c["numbers"] = [label(value, quote)]
    c["per"] = per
    if cfg.module == "quantity":
        unit = cfg.expected.unit
        c.update(unit=label(unit, "items" if unit == "item" else unit), period=None)
    data = v.grounded(
        {"claims": [c]}, v.locations(text, []), ["Resend"], module=cfg.module, document=document
    )
    return v.grade(cfg, data)


@pytest.mark.parametrize("document", [False, True])
def test_price_and_quantity_require_the_whole_phrase(document):
    for rule, text in (
        (
            {**PRICE, "expected": {**PRICE["expected"], "amount": 1_500_000}},
            "Resend: USD 1.5 million per month.",
        ),
        (
            {**QUANTITY, "expected": {"value": 1_500_000, "unit": "item"}},
            "Resend: 1.5 million items.",
        ),
    ):
        for value in (1_500_000, "1.5 million"):
            assert amount(rule, text, value, "1.5 million", document=document)["status"] == "match"
        for value, quote in [(1.5, "1.5 million"), (1.5, "1.5"), (1_500_000, "1.5")]:
            with pytest.raises(ValueError, match="extracted number"):
                amount(rule, text, value, quote, document=document)


def test_scaled_denominator_preserves_units_and_rates():
    rule = {
        **PRICE,
        "expected": {
            "amount": 2,
            "currency": "USD",
            "per": {"value": 1000, "unit": "email"},
            "period": "month",
        },
    }
    text = "Resend: USD 2 thousand per 1 million emails per month."
    basis = {**label(1_000_000, "per 1 million emails"), "unit": "email"}
    assert amount(rule, text, 2000, "2 thousand", per=basis)["status"] == "match"
    with pytest.raises(ValueError, match="denominator"):
        amount(rule, text, 2000, "2 thousand", per=dict(basis, value=1))
    per_byte = {**label(1, "per 1 B"), "unit": "B"}
    rule["expected"]["per"] = {"value": 1, "unit": "B"}
    text = "Resend: USD 2 per 1 B per month."
    assert amount(rule, text, 2, "2", per=per_byte)["status"] == "match"


def test_short_scale_needs_currency_context_and_cannot_consume_unit():
    with pytest.raises(UnresolvedValue):
        normalized("30M", "integer")
    for value in (30, 30_000_000):
        with pytest.raises(ValueError, match="extracted number"):
            field("Vendor: 30M.", value, "30M")
    price = {**PRICE, "expected": {**PRICE["expected"], "amount": 30_000_000}}
    assert amount(price, "Resend: USD 30M per month.", 30_000_000, "30M")["status"] == "match"
    for unit in ["MB", "Mbps", "m", "B"]:
        q = {**QUANTITY, "expected": {"value": 30, "unit": unit}}
        assert amount(q, f"Resend: 30 {unit}.", 30, f"30 {unit}")["status"] == "match"
