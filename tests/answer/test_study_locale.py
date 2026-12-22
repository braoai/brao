"""The reference, quote and result all belong to one study, even in a shared process."""

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError
from ruamel.yaml import YAML

from brao.answer import verification as v
from brao.calibration.answer_verification import VerificationPlan, rules_for
from brao.config.briefs import BriefStudy
from brao.config.normalization import UnresolvedValue, normalized
from tests.answer.test_fact_records import SOURCE, claim, part


def study(rule, locale=None):
    raw = YAML().load(Path(__file__).parents[2] / "skills/brao-study/assets/study.yml")
    raw["verification_rules"] = {"limit": {"type": "factual", "source": SOURCE, **rule}}
    raw["verify"] = {"limit": "final_turn"}
    if locale is not None:
        raw["locale"] = locale
    return BriefStudy.model_validate(raw)


@pytest.mark.parametrize(
    ("locale", "quoted", "value"),
    [
        ("ru-RU", "1,500", Decimal("1.5")),
        ("en", "1,500", 1500),
        ("de-DE", "1.500,25", Decimal("1500.25")),
        ("de-DE", "1,5 Milliarden", 1_500_000_000),
        ("fr-FR", "1,5 million", 1_500_000),
        ("es-ES", "1,5 mil millones", 1_500_000_000),
        ("zh-CN", "3万", 30_000),
        ("ru", "1,500 million", 1_500_000_000),
        ("ru", "1.5 billion", 1_500_000_000),
        ("en", "1,5 миллиона", 1_500_000),
        ("ru", "30,000,000", 30_000_000),
        ("en-IN", "1,50,000", 150_000),
    ],
)
def test_record(locale, quoted, value):
    rule = study(
        {"schema": {"count": {"type": "number"}}, "expected": {"count": quoted}}, locale
    ).verification_rules["limit"]
    assert rule.attributes["count"].typed(quoted) == value
    request = VerificationPlan.claim_request(rule, "count")
    assert "locale" not in request["schema"]["count"]
    refs = v.locations(f"Vendor offers {quoted} items", [])

    def extract(raw, quote):
        return v.grounded(
            {"claims": [claim(count=part(raw, quote))]},
            refs,
            ["Vendor"],
            module="record",
            request=request,
            locale=rule.locale,
        )

    assert v.grade(rule, extract(quoted, quoted))["status"] == "match"
    assert v.grade(rule, extract(float(value), quoted))["status"] == "match"
    with pytest.raises(ValueError, match="extracted number"):
        extract(int(quoted[0]), quoted[0])


def test_locale_is_local_and_canonical():
    schema = {"fields": {"size": {"type": "number", "const": "1,500"}}}
    ru, en = study(schema, "ru-ru"), study(schema)
    for cfg, tag, value in [(ru, "ru-RU", 1.5), (en, "en", 1500), (ru, "ru-RU", 1.5)]:
        assert cfg.locale == tag
        rule = rules_for(cfg, set())["@study"]["limit/size"].rule
        assert rule.locale == tag
        assert rule.expected.normalize("1,500") == value
        assert v.reference(rule)["normalizer"]["locale"] == tag
        cfg.model_dump_json(warnings="error")
    # JSON numbers have decimal dots even when prose uses dots for grouping.
    assert normalized(1.125, "number", locale="de-DE") == Decimal("1.125")
    assert normalized("1.125", "number", locale="de-DE") == 1125
    for bad in ("zz-ZZ", "../../fr", "EN@latin", "ru_RU"):
        with pytest.raises(ValidationError, match="locale"):
            study(schema, bad)


def test_date_order_and_months():
    def read(raw, tag):
        return normalized(raw, "string", "date", locale=tag)

    assert read("03/04/2028", "en-GB") == "2028-04-03"
    assert read("03/04/2028", "en-US") == "2028-03-04"
    assert read("03.04.2028", "ru-RU") == "2028-04-03"
    assert read("15 августа 2028 г.", "ru") == "2028-08-15"  # noqa: RUF001
    assert read("Aug 15, 2028", "ru-RU") == "2028-08-15"
    assert read("15. März 2028", "de") == "2028-03-15"
    with pytest.raises(UnresolvedValue, match="ambiguous"):
        read("03/04/2028", "en")


def test_russian_rates_and_units():
    rule = study(
        {
            "module": "price",
            "expected": {
                "currency": "RUB",
                "amount": "1,50",
                "period": "month",
                "per": {"value": "1 тыс.", "unit": "email"},
            },
        },
        "ru-RU",
    ).verification_rules["limit"]
    text = "Vendor — 1,50 рублей за 1 тыс. писем в месяц."
    c = {
        "scope": "applies",
        "subject": part("Vendor"),
        "form": "total",
        "numbers": [part("1,50")],
        "unit": part("RUB", "рублей"),
        "per": {**part(1000, "за 1 тыс. писем"), "unit": "email"},
        "period": part("month", "месяц"),
    }
    refs = v.locations(text, [])
    data = v.grounded({"claims": [c]}, refs, ["Vendor"], locale=rule.locale)
    assert v.grade(rule, data)["status"] == "match"
    c["unit"] = part("RUB", "писем")
    assert (
        v.grade(rule, v.grounded({"claims": [c]}, refs, ["Vendor"], locale=rule.locale))["status"]
        == "ambiguous"
    )
    quantity = study(
        {"module": "quantity", "expected": {"value": "1,5 млн", "unit": "row"}}, "ru"
    ).verification_rules["limit"]
    refs = v.locations("Vendor — 1,5 млн строк", [])
    c.update(unit=part("row", "строк"), numbers=[part(1500000, "1,5 млн")], per=None, period=None)
    data = v.grounded({"claims": [c]}, refs, ["Vendor"], module="quantity", locale=quantity.locale)
    assert v.grade(quantity, data)["status"] == "match"
