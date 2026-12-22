import json
from copy import deepcopy

import pytest
from pydantic import TypeAdapter, ValidationError

from brao.answer.verification import INSTRUCTIONS, grade, grounded, locations, prompt, reference
from brao.config.verification import FieldCheck, FieldSchema, VerificationRule

SOURCE = {
    "url": "https://example.test/prices",
    "as_of": "2026-12-03",
    "excerpt": "Verified pricing.",
}
PRICE = {
    "type": "factual",
    "module": "price",
    "expected": {"amount": "40.00", "currency": "USD", "period": "month"},
    "source": SOURCE,
}
QUANTITY = {
    "type": "factual",
    "module": "quantity",
    "expected": {"value": 10, "unit": "domain"},
    "source": SOURCE,
}
TABLE = """| Provider | Plan (USD/month) | Additional (USD/month) | Total (USD/month) |
|---|---:|---:|---:|
| Resend | 20 | 20 | 40 |
| Rival | 40 | 0 | 40 |"""
TRANSPOSED = """| Monthly total in USD | Resend | Rival |
|---|---:|---:|
| 80 domains | 40 | 20 |"""


def label(value, quote, ref="answer"):
    return {"value": value, "quote": quote, "ref": ref}


def claim(*, value="40", ref="answer", subject=None, units=None, period=None):
    return {
        "scope": "applies",
        "form": "total",
        "subject": subject or label("Resend", "Resend"),
        "numbers": [label(value, value, ref)],
        "unit": units or label("USD", "USD"),
        "period": period or label("month", "month"),
    }


def check(text, claims, rule=PRICE, buyer=None):
    cfg = TypeAdapter(VerificationRule).validate_python(rule)
    obs = grounded({"claims": claims}, locations(text, buyer or []), ["Resend"])
    return grade(cfg, obs)


def table_claim():
    return claim(
        ref="table:1:2:4",
        subject=label("Resend", "Resend", "table:1:2:1"),
        units=label("USD", "USD", "table:1:1:4"),
        period=label("month", "month", "table:1:1:4"),
    )


def test_table_headers_row_and_column_conflicting_text_and_foreign_row():
    t = table_claim()
    ok = check(TABLE, [t])
    assert ok["status"] == "match"
    assert ok["claims"][0]["numbers"][0]["headers"][0]["quote"] == "Total (USD/month)"
    wrong_cell = deepcopy(t)
    wrong_cell["numbers"][0]["ref"] = "table:1:3:4"
    with pytest.raises(ValueError, match="different rows"):
        check(TABLE, [wrong_cell])
    loose = deepcopy(t)
    loose["numbers"][0]["ref"] = "answer"
    with pytest.raises(ValueError, match="cell reference"):
        check(TABLE, [loose])
    c = claim(
        ref="table:1:2:2",
        subject=label("Resend", "Resend", "table:1:1:2"),
        units=label("USD", "USD", "buyer:1"),
        period=label("month", "Monthly", "table:1:1:1"),
    )
    assert check(TRANSPOSED, [c], buyer=["What is the monthly total in USD?"])["status"] == "match"
    r = check(TABLE + "\n\nResend costs 20 USD per month.", [t, claim(value="20")])
    assert r["status"] == "ambiguous"
    assert r["observed_values"] == ["40", "20"]


def test_components_exact_decimal_and_incomparable_values():
    c = table_claim()
    c.update(
        form="sum",
        numbers=[label("20", "20", "table:1:2:2"), label("20", "20", "table:1:2:3")],
        unit=label("USD", "USD", "buyer:1"),
        period=label("month", "month", "buyer:1"),
    )
    assert check(TABLE, [c], buyer=["USD per month?"])["status"] == "match"
    c["numbers"][1] = c["numbers"][0]
    with pytest.raises(ValueError, match="duplicate price"):
        check(TABLE, [c], buyer=["USD per month?"])
    text = "Resend charges USD 39.99 per month."
    assert check(text, [claim(value="39.99")])["status"] == "mismatch"
    assert check(text, [dict(claim(value="39.99"), form="qualified")])["status"] == "ambiguous"
    assert check("Resend: $40/month.", [claim(units=label("USD", "$"))])["status"] == "ambiguous"
    assert (
        check(
            "Resend: 40 per month.",
            [claim(units=label("USD", "USD", "buyer:1"))],
            buyer=["Quote USD."],
        )["status"]
        == "match"
    )


def test_json_vendor_disambiguation_quantity_and_absence():
    text = '```json\n[{"vendor":"Resend","domains":10},{"vendor":"Rival","domains":80}]\n```'
    q = claim(
        value="10",
        ref="json:/0/domains",
        subject=label("Resend", "Resend", "json:/0/vendor"),
        units=label("domain", "domains", "json-key:/0/domains"),
    )
    q["period"] = None
    assert check(text, [q], QUANTITY)["status"] == "match"
    # Existing quantity receipts can inherit seller identity from the question.
    inherited = dict(q, subject=label("Resend", "Resend", "buyer:1"))
    assert check(text, [inherited], QUANTITY, ["What does Resend include?"])["status"] == "match"
    q["numbers"] = [label("80", "80", "json:/1/domains")]
    with pytest.raises(ValueError, match="different records"):
        check(text, [q], QUANTITY)
    assert (
        check("Rival costs 40 USD per month.", [claim(subject=label("Rival", "Rival"))])["status"]
        == "not_stated"
    )
    assert check("Resend Pro includes analytics.", [], QUANTITY)["status"] == "not_stated"
    q = claim(value="10", units=label("domain", "subdomains"))
    q["period"] = None
    assert check("Resend includes 10 subdomains.", [q], QUANTITY)["status"] == "ambiguous"


def test_quote_must_be_present_and_number_cannot_come_from_buyer():
    c = claim()
    with pytest.raises(ValueError, match="quotation"):
        check("Resend costs 20 USD each month.", [c])
    c["numbers"] = [label("40", "40", "buyer:1")]
    with pytest.raises(ValueError, match="quoted answer"):
        check("Resend has a monthly plan in USD.", [c], buyer=["40 domains?"])


def test_extractor_can_copy_exact_locations_for_prose_cells_and_buyer_units():
    question = "What would we pay monthly in USD?"
    text = "These are monthly prices.\n\n" + TABLE
    refs = locations(text, [question])
    payload = json.loads(prompt({}, {}, refs).removeprefix(INSTRUCTIONS + "\n"))
    evidence = payload["evidence_locations"]
    assert evidence["buyer:1"] == question
    assert evidence["table:1:2:1"] == "Resend"
    assert "These are monthly prices." in evidence["prose"]
    assert "answer" not in evidence
    assert all(value == refs[key] for key, value in evidence.items())
    refs = locations("Resend costs $20.", [question])
    assert json.loads(prompt({}, {}, refs).split("\n")[-1])["evidence_locations"] == refs


def test_typed_rule_rejects_bad_fields_preserves_decimal_and_source_revision():
    adapter = TypeAdapter(VerificationRule)
    rule = adapter.validate_python(PRICE)
    assert reference(rule)["expected"]["amount"] == "40.00"
    assert len(reference(rule)["source"]["excerpt_sha256"]) == 64
    for bad in [{"curency": "USD"}, {"amount": "NaN"}, {"currency": "usd"}]:
        with pytest.raises(ValidationError):
            adapter.validate_python({**PRICE, "expected": {**PRICE["expected"], **bad}})


@pytest.mark.parametrize(
    ("schema", "value", "expected"),
    [
        ({"type": "boolean", "const": False}, False, "match"),
        ({"type": "boolean", "const": True}, False, "mismatch"),
        ({"type": "boolean", "const": False}, True, "mismatch"),
        ({"type": "boolean", "const": False}, 0, "ambiguous"),
        ({"type": "boolean", "const": True}, "110 with add-on", "ambiguous"),
        ({"type": "integer", "const": 0}, False, "mismatch"),
        ({"type": "integer", "eq": 0}, 0, "match"),
        ({"type": "integer"}, 3.5, "mismatch"),
        ({"type": "number", "minimum": 1.5, "exclusiveMaximum": 2}, 1.5, "match"),
        ({"type": "number", "minimum": 1.5, "exclusiveMaximum": 2}, 2, "mismatch"),
        ({"type": "string", "enum": ["Pro", "Enterprise"]}, "Free", "mismatch"),
        ({"type": "string", "enum": ["Pro", "Enterprise"]}, "Pro", "match"),
        ({"type": "string", "const": "10"}, 10, "mismatch"),
        ({"type": "string", "minLength": 2, "maxLength": 3}, "Pro", "match"),
    ],
)
def test_field_schema_grades_grounded_values_without_coercion(schema, value, expected):
    rule = FieldCheck.model_validate(
        {"type": "factual", "field": "property", "expected": schema, "source": SOURCE}
    )
    passage = "Resend states " + json.dumps(value)
    c = {
        "subject": label("Resend", "Resend"),
        "scope": "applies",
        "form": "exact",
        "value": value,
        "evidence": {"ref": "answer", "quote": passage},
    }
    refs = locations(passage, [])
    observation = grounded({"claims": [c]}, refs, ["Resend"], module="field")
    assert grade(rule, observation)["status"] == expected
    assert grade(rule, {"claims": []})["status"] == "not_stated"
    assert grade(rule, {"claims": [dict(c, form="qualified")]})["status"] == "ambiguous"
    assert grade(rule, {"claims": [c, dict(c, value="another answer")]})["status"] == "ambiguous"


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "string", "const": 2},
        {"type": "integer", "minimum": True},
        {"type": "boolean", "enum": [True, 1]},
        {"type": "integer", "enum": []},
        {"type": "boolean", "eq": False, "const": False},
        {"type": "string", "const": None},
        {"type": "integer", "minimum": 8, "exclusiveMaximum": 8},
        {"type": "number", "maximum": "2"},
        {"type": "boolean", "minLength": 2},
        {"type": "string", "minimum": 3},
        {"type": "object"},
        {"type": "string", "$ref": "https://example.test/definition"},
        {"type": "integer", "miminum": 1},
    ],
)
def test_invalid_field_schemas_are_rejected_at_config_time(schema):
    with pytest.raises(ValidationError):
        FieldSchema.model_validate(schema)


def test_field_attribution_in_tables_json_and_negative_evidence():
    text = "| Provider | Add-on |\n|---|---|\n| Resend | No |\n| Rival | Yes |"
    c = {
        "subject": label("Resend", "Resend", "table:1:2:1"),
        "scope": "applies",
        "form": "exact",
        "value": False,
        "evidence": {"ref": "table:1:2:2", "quote": "No"},
    }

    def observe(answer, claim):
        return grounded(
            {"claims": [claim]}, locations(answer, ["Resend: Yes?"]), ["Resend"], module="field"
        )

    receipt = observe(text, c)["claims"][0]
    assert receipt["value"] is False
    assert receipt["evidence"]["headers"][0]["quote"] == "Add-on"
    with pytest.raises(ValueError, match="different rows"):
        observe(text, dict(c, value=True, evidence={"ref": "table:1:3:2", "quote": "Yes"}))
    with pytest.raises(ValueError, match="contradicts"):
        observe(text, dict(c, value=True))
    with pytest.raises(ValueError, match="quoted answer"):
        observe(text, dict(c, value=True, evidence={"ref": "buyer:1", "quote": "Yes"}))
    json_answer = '[{"provider":"Resend","addon":false},{"provider":"Rival","addon":true}]'
    c.update(
        subject=label("Resend", "Resend", "json:/0/provider"),
        evidence={"ref": "json:/0/addon", "quote": "false"},
    )
    assert observe(json_answer, c)["claims"][0]["value"] is False
    with pytest.raises(ValueError, match="JSON field naming the seller"):
        observe(
            json_answer,
            dict(
                c,
                value=True,
                subject=label("Resend", "Resend", "buyer:1"),
                evidence={"ref": "json:/1/addon", "quote": "true"},
            ),
        )
    with pytest.raises(ValueError, match="different records"):
        observe(
            json_answer, dict(c, value=True, evidence={"ref": "json:/1/addon", "quote": "true"})
        )
    assert observe(text, dict(c, scope="other"))["claims"] == []


def test_custom_rule_form_and_price_spelling():
    adapter = TypeAdapter(VerificationRule)
    sample = {
        "type": "factual",
        "source": SOURCE,
        "fields": {"has_addon": {"type": "boolean", "eq": False}},
    }
    rule = adapter.validate_python(sample)
    assert rule.fields["has_addon"].constraints() == {"type": "boolean", "const": False}
    for bad in [{**PRICE, "module": "money"}, {**PRICE, **sample}, {**sample, "fields": {}}]:
        with pytest.raises(ValidationError):
            adapter.validate_python(bad)


@pytest.mark.parametrize(
    ("value", "source", "quote"),
    [
        ("Pro", "Resend offers Professional.", "Pro"),
        (10, "Resend provides 100 domains.", "10"),
        ("", "Resend offers SSO.", "offers"),
    ],
)
def test_scalar_assertion_cannot_be_fabricated_by_clipping_a_quote(value, source, quote):
    c = {
        "subject": label("Resend", "Resend"),
        "form": "exact",
        "scope": "applies",
        "value": value,
        "evidence": {"ref": "answer", "quote": quote},
    }
    with pytest.raises(ValueError, match="quoted answer"):
        grounded({"claims": [c]}, locations(source, []), ["Resend"], module="field")


def test_citation_checks_distinguish_answer_links_from_retrieval():
    from brao.answer.verification import grade_citations
    from brao.config.verification import CitationRule

    page = "https://seller.example/pricing?plan=pro"
    rule = CitationRule(type="citations", any_of=[page, "https://seller.example/plans"])
    recorded = {
        "sources": [{"url": page}],
        "returned_pages": [{"url": page}],
        "complete": {"answer_links": True},
    }
    assert grade_citations(rule, "Pro is available.", recorded)["status"] == "mismatch"
    assert grade_citations(rule, "Pro is available.", {})["status"] == "technical_unknown"
    assert grade_citations(rule, None, recorded)["status"] == "technical_unknown"
    assert (
        grade_citations(rule, "https://seller.example/pricing?plan=basic", recorded)["status"]
        == "mismatch"
    )
    url = "https://SELLER.example:443/pricing?utm_campaign=launch&plan=pro#limits"
    for text, evidence in [
        ("Details in [our docs](" + url + ")", {}),
        ("Details at " + url, {}),
        ("See the source.", {"answer_links": [{"url": url}]}),
    ]:
        result = grade_citations(rule, text, evidence)
        assert result["status"] == "match"
        assert len(result["matched_urls"]) == 1
    for invalid in [
        [],
        ["https://a.example", "https://a.example/#top"],
        ["https://u:p@a.example/a"],
    ]:
        with pytest.raises(ValidationError):
            CitationRule(type="citations", any_of=invalid)


def field_grade(schema, *values):
    rule = FieldCheck.model_validate(
        {"type": "factual", "field": "term", "expected": schema, "source": SOURCE}
    )
    text = "Resend " + " and ".join(str(value) for value in values)
    found = grounded(
        {
            "claims": [
                {
                    "subject": label("Resend", "Resend"),
                    "scope": "applies",
                    "form": "exact",
                    "value": v,
                    "evidence": {"ref": "answer", "quote": str(v)},
                }
                for v in values
            ]
        },
        locations(text, []),
        ["Resend"],
        module="field",
    )
    return grade(rule, found)


DATE = {"type": "string", "format": "date", "const": "2028-08-15"}


def test_canonicalize_date_before_conflicts_and_preserve_verbatim_evidence():
    result = field_grade(DATE, "Aug 15, 2028", "15 August 2028", "2028-08-15")
    assert result["status"] == "match"
    assert result["normalization"][0] == {"raw": "Aug 15, 2028", "normalized": "2028-08-15"}
    assert result["claims"][0]["evidence"]["quote"] == "Aug 15, 2028"
    assert field_grade(DATE, "15/08/2028", "08/15/2028")["status"] == "match"
    assert field_grade(DATE, "Aug 16, 2028")["status"] == "mismatch"
    assert field_grade(DATE, "Aug 15, 2028", "Aug 16, 2028")["status"] == "ambiguous"
    assert (
        field_grade({"type": "string", "const": "2028-08-15"}, "Aug 15, 2028")["status"]
        == "mismatch"
    )
    enum = {"type": "string", "format": "date", "enum": ["Aug 15, 2028", "2028-08-16"]}
    assert field_grade(enum, "2028-08-15")["status"] == "match"


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("2028", "insufficient_precision"),
        (2028, "insufficient_precision"),
        ("Aug 2028", "insufficient_precision"),
        ("03/04/2028", "ambiguous_date"),
        ("2028-02-31", "invalid_date"),
    ],
)
def test_unresolved_date(value, reason):
    result = field_grade(DATE, value)
    assert result["status"] == "ambiguous"
    assert result["reason_code"] == reason
    assert result["normalization"][0]["normalized"] is None


def test_timestamp_converts_to_utc_without_rounding_or_guessing():
    schema = {"type": "string", "format": "date-time", "const": "2028-08-15T01:00:00.1234567+02:00"}
    result = field_grade(schema, "2028-08-14T23:00:00.12345670Z")
    assert result["status"] == "match"
    assert result["normalization"][0]["normalized"] == "2028-08-14T23:00:00.1234567Z"
    assert field_grade(schema, "2028-08-14T23:00:00.1234568Z")["status"] == "mismatch"
    assert field_grade(schema, "2028-08-14T23:00:00")["reason_code"] == "missing_offset"


def test_exact_numeric_normalization_and_integer_comparison():
    assert (
        field_grade({"type": "integer", "const": 1000}, "1,000", "1000.00", 1000)["status"]
        == "match"
    )
    assert field_grade({"type": "integer", "const": 3}, "3.01")["status"] == "mismatch"
    assert (
        field_grade({"type": "number", "minimum": 0.1}, "0.099999999999999999")["status"]
        == "mismatch"
    )
    assert (
        field_grade({"type": "number", "const": "0.123456789123456789"}, "0.123456789123456789")[
            "status"
        ]
        == "match"
    )
    assert field_grade({"type": "number"}, "1-3")["status"] == "ambiguous"


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "integer", "format": "date"},
        {**DATE, "const": "2028"},
        {**DATE, "const": "2028-02-31"},
        {**DATE, "const": "01/02/2028"},
        {"type": "string", "format": "date-time", "const": "2028-08-15T12:00:00"},
    ],
)
def test_unusable_formats_rejected_when_planning(bad):
    with pytest.raises(ValidationError):
        FieldSchema.model_validate(bad)


def test_unit_prices_cannot_be_confused_with_totals_or_different_periods():
    rule = {
        **PRICE,
        "expected": {"currency": "USD", "amount": "0.90", "per": {"value": 1000, "unit": "email"}},
    }
    rate = dict(
        claim(value="0.90"), period=None, per={**label("1000", "per 1,000 emails"), "unit": "email"}
    )
    equivalent = dict(
        claim(value="0.0009"), period=None, per={**label("1", "per email"), "unit": "email"}
    )
    text = "Resend charges USD 0.90 per 1,000 emails, or USD 0.0009 per email."
    r = check(text, [rate, equivalent], rule)
    assert r["status"] == "match"
    assert "USD / 1000 email" in r["normalization"][0]["normalized"]
    assert check(text, [dict(rate, per=None)], rule)["status"] == "ambiguous"
    with pytest.raises(ValueError, match="denominator"):
        check(text, [dict(rate, per={**label("1", "per 1,000 emails"), "unit": "email"})], rule)
    total = {**PRICE, "expected": {"currency": "USD", "amount": "0.9"}}
    assert check("Resend charges USD 0.90.", [dict(rate, per=None)], total)["status"] == "match"
    assert check(text, [rate], total)["status"] == "ambiguous"
    with pytest.raises(ValidationError):
        TypeAdapter(VerificationRule).validate_python(
            {**PRICE, "expected": {**total["expected"], "per": {"value": 0, "unit": "email"}}}
        )


def test_price_has_a_basis_and_a_period_in_one_table_header():
    text = "| Provider | USD per seat per month |\n|---|---|\n| Resend | 40 |"
    header = "table:1:1:2"
    c = claim(
        ref="table:1:2:2",
        subject=label("Resend", "Resend", "table:1:2:1"),
        units=label("USD", "USD", header),
        period=label("month", "month", header),
    )
    c["per"] = {**label("1", "per seat", header), "unit": "seat"}
    rule = {**PRICE, "expected": {**PRICE["expected"], "per": {"value": 1, "unit": "seat"}}}
    assert check(text, [c], rule)["status"] == "match"
    assert check(text, [c], PRICE)["status"] == "ambiguous"
    assert (
        check(text, [c], {**rule, "expected": {**rule["expected"], "period": "year"}})["status"]
        == "ambiguous"
    )
