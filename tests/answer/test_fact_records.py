"""One value and its qualifiers must come from the same supported assertion."""

import json

import pytest
from jsonschema import Draft202012Validator

from brao.answer import fact_records as records
from brao.answer import verification as v
from brao.calibration.answer_verification import VerificationPlan
from brao.config.verification import RecordRule

SOURCE = {"url": "https://example.test/limits", "as_of": "2026-12-19"}
LIMIT = {
    "type": "factual",
    "claim": "Maximum rows for one sheet",
    "schema": {"regime": {"type": "string"}, "value": {"type": "integer"}},
    "by": ["regime"],
    "expected": {"regime": "Grid View", "value": 20_000},
    "source": SOURCE,
}
RULE = RecordRule.model_validate(LIMIT)
FLAG = RecordRule.model_validate(
    {
        "type": "factual",
        "claim": "Does sorting affect other users?",
        "schema": {"fact": {"type": "boolean"}},
        "expected": {"fact": False},
        "source": SOURCE,
    }
)


def part(value, quote=None, ref="answer"):
    return {"value": value, "ref": ref, "quote": quote or str(value)}


def claim(**fields):
    return {"subject": part("Vendor"), "form": "exact", "fields": fields}


def request(rule=RULE):
    return VerificationPlan.claim_request(rule, "limit")


def observe(text, *claims, rule=RULE, buyer=None):
    return v.grounded(
        {"claims": list(claims)},
        v.locations(text, buyer or []),
        ["Vendor"],
        module="record",
        request=request(rule),
    )


def test_closed_schema_is_per_check_and_blind_to_reference_and_source():
    checks = {"c1": request(), "c2": request(FLAG)}
    schema = records.response_schema(checks)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    reply = {
        "checks": {
            "c1": {"claims": [claim(regime=None, value=part("120"))]},
            "c2": {"claims": [claim(fact=part(False, "No"))]},
        }
    }
    assert validator.is_valid(reply)
    row = reply["checks"]["c1"]["claims"][0]["fields"]
    row["regime"] = {"all": "every view", "ref": "answer", "quote": "every view"}
    assert validator.is_valid(reply)
    row["value"] = row["regime"]
    assert not validator.is_valid(reply)
    row.pop("value")
    assert not validator.is_valid(reply)
    row["value"] = part(False)
    assert not validator.is_valid(reply)
    row["value"] = part(100)
    row["extra"] = None
    assert not validator.is_valid(reply)
    prompt = v.prompt({"target_answer": "Vendor has 120 rows."}, checks, {})
    for secret in ("Grid View", "20000", "example.test", "expected"):
        assert secret not in prompt + json.dumps(schema)
    assert (
        request(RecordRule.model_validate({**LIMIT, "expected": {"regime": "Other", "value": 33}}))
        == checks["c1"]
    )
    ref = v.reference(RULE)
    assert ref["schema"] == LIMIT["schema"]
    assert ref["module"] == "record"
    assert ref["protocol"] == records.PROTOCOL


def test_context_examples_guide_extraction_without_restricting_names_or_sharing_references():
    description = "Copy the plan name alone, for example Basic or Enterprise. Allow other names."
    rule = RecordRule.model_validate(
        {
            **LIMIT,
            "schema": {
                "plan": {"type": "string", "description": description},
                "value": {"type": "integer"},
            },
            "by": ["plan"],
            "expected": {"plan": "Enterprise", "value": 20_000},
        }
    )
    checks = {"c1": request(rule)}
    assert description in v.prompt({"target_answer": "Vendor"}, checks, {})
    assert "expected" not in checks["c1"]
    for label, status in (("Enterprise", "match"), ("Unlimited", "not_stated")):
        sentence = f"Vendor supports 20,000 rows on {label} only."
        c = claim(plan=part(label, f"{label} only"), value=part(20_000, sentence))
        observed = observe(sentence, c, rule=rule)
        assert v.grade(rule, observed)["status"] == status
        assert observed["claims"][0]["fields"]["plan"]["quote"] == f"{label} only"


def test_record_grounding_preserves_headers_rejects_join_across_table_or_json_rows():
    text = "| Provider | View | Limit |\n|---|---|---|\n| Vendor | Grid View | 20,000 |\n| Vendor | Table View | 100,000 |"
    c = claim(
        regime=part("Grid View", ref="table:1:2:2"), value=part(20_000, "20,000", "table:1:2:3")
    )
    c["subject"] = part("Vendor", ref="table:1:2:1")
    actual = observe(text, c)
    assert actual["claims"][0]["fields"]["value"]["headers"][0]["quote"] == "Limit"
    c["fields"]["regime"] = part("Table View", ref="table:1:3:2")
    with pytest.raises(ValueError, match="different rows"):
        observe(text, c)
    text = '[{"company":"Vendor","mode":"Grid","limit":20000},{"company":"Vendor","mode":"Table","limit":100000}]'
    c = claim(regime=part("Grid", ref="json:/0/mode"), value=part(20_000, ref="json:/0/limit"))
    c["subject"] = part("Vendor", ref="json:/0/company")
    assert observe(text, c)["claims"]
    c["fields"]["regime"] = part("Table", ref="json:/1/mode")
    with pytest.raises(ValueError, match="different records"):
        observe(text, c)


@pytest.mark.parametrize(
    "fields",
    [
        {"value": part(20000)},
        {"value": part(20000), "regime": None, "extra": None},
        {"value": part(20000), "regime": part("Grid View")},
        {"value": part(20000), "regime": part("Grid View", ref="buyer:1")},
        {"value": part(False, "20,000"), "regime": None},
        {"value": part(20, "20"), "regime": None},
        {"value": {"all": "20,000", "quote": "20,000", "ref": "answer"}, "regime": None},
        {"value": None, "regime": None},
    ],
)
def test_bad_receipt_is_an_extraction_error(fields):
    with pytest.raises(ValueError, match=r"field|evidence|passage|number"):
        observe("Vendor limit 20,000", claim(**fields), buyer=["Grid View?"])


def limit_claim(view, cap):
    text = "Vendor " + (view or "") + f" has a limit of {cap} rows."
    return text, claim(regime=part(view) if view else None, value=part(cap, text))


def limits(*rows, rule=RULE):
    texts, claims = zip(*(limit_claim(*row) for row in rows), strict=True)
    return v.grade(rule, observe(" ".join(texts), *claims, rule=rule))


def test_local_match_is_selected_by_context_and_checks_all_assertions():
    grid = ("Grid View", 20_000)
    table = ("Table View", 100_000)
    assert limits(grid, table)["status"] == "match"
    assert limits(("grid view", "20,000"), grid)["status"] == "match"
    assert limits(table)["status"] == "not_stated"
    assert limits(("Grid View", 50_000), table)["status"] == "mismatch"
    assert limits(("Grid View", 50_000), grid)["reason_code"] == "conflicting_values"
    missing = limits((None, 20_000))
    assert missing["status"] == "ambiguous"
    assert missing["normalization"][0]["problems"] == {"regime": "missing"}
    assert limits(("Grid View", 20_000), (None, 50_000))["status"] == "ambiguous"
    assert v.grade(RULE, {"claims": []})["status"] == "not_stated"
    label_only = observe("Vendor Grid View", claim(regime=part("Grid View"), value=None))
    assert v.grade(RULE, label_only)["status"] == "not_stated"
    text, c = limit_claim("Grid View", 20_000)
    assert v.grade(RULE, observe(text, dict(c, form="qualified")))["status"] == "ambiguous"


def test_context_label_can_use_configured_case_but_the_quote_must_be_exact():
    sentence = "Vendor supports 20,000 rows in grid view only."
    c = claim(regime=part("Grid View", "grid view only"), value=part(20_000, sentence))
    result = v.grade(RULE, observe(sentence, c))
    assert result["status"] == "match"
    assert result["claims"][0]["fields"]["regime"]["quote"] == "grid view only"
    c["fields"]["regime"]["quote"] = "Grid View only"
    c["fields"]["value"]["quote"] = sentence.replace("grid view", "Grid View")
    with pytest.raises(ValueError, match="unverified quotation"):
        observe(sentence, c)


def test_explicit_every_plan_does_not_infer_a_view():
    rule = RecordRule.model_validate(
        {
            **LIMIT,
            "schema": {**LIMIT["schema"], "plan": {"type": "string"}},
            "by": ["regime", "plan"],
            "expected": {"plan": "Enterprise", "regime": "Table View", "value": 100_000},
        }
    )
    text = "Vendor fails the 20,000-row test on every plan."
    universal = {"all": "every plan", "ref": "answer", "quote": "every plan"}
    c = claim(regime=None, plan=universal, value=part(20_000, text))
    actual = v.grade(rule, observe(text, c, rule=rule))
    assert actual["status"] == "ambiguous"
    assert actual["normalization"][0]["problems"] == {"regime": "missing"}
    for mode, status in (("Grid View", "not_stated"), ("Table View", "mismatch")):
        sentence = f"Vendor {mode} fails the 20,000-row test on every plan."
        c = claim(regime=part(mode), plan=universal, value=part(20_000, sentence))
        assert v.grade(rule, observe(sentence, c, rule=rule))["status"] == status


def test_two_partial_assertions_never_make_one_match():
    rule = RecordRule.model_validate(
        {
            **LIMIT,
            "schema": {**LIMIT["schema"], "cells": {"type": "integer"}},
            "expected": {**LIMIT["expected"], "cells": 500_000},
        }
    )
    first, a = limit_claim("Grid View", 20_000)
    a["fields"]["cells"] = None
    second = "Vendor Grid View has 500,000 cells."
    b = claim(regime=part("Grid View"), value=None, cells=part(500000, second))
    assert v.grade(rule, observe(first + " " + second, a, b, rule=rule))["status"] == "ambiguous"
    together = "Vendor Grid View has 500,000 cells and 20,000 rows."
    c = claim(
        regime=part("Grid View"), value=part(20_000, together), cells=part(500000, "500,000 cells")
    )
    assert v.grade(rule, observe(together, c, rule=rule))["status"] == "match"


def test_singular_flag_date_and_decimal():
    c = claim(fact=part(False, "No"))
    assert v.grade(FLAG, observe("Vendor: No", c, rule=FLAG))["status"] == "match"
    for field, raw, expected, status in [
        ({"type": "string", "format": "date"}, "Aug 15, 2028", "2028-08-15", "match"),
        ({"type": "string", "format": "date"}, "2028", "2028-08-15", "ambiguous"),
        ({"type": "number"}, "0.12400000000000000001", "0.124", "mismatch"),
        ({"type": "number"}, "0.12400", "0.124", "match"),
    ]:
        rule = RecordRule.model_validate(
            {**LIMIT, "schema": {"fact": field}, "by": [], "expected": {"fact": expected}}
        )
        c = claim(fact=part(raw))
        result = v.grade(rule, observe(f"Vendor {raw}", c, rule=rule))
        assert result["status"] == status
        assert result["normalization"][0]["raw"]["fact"] == raw


@pytest.mark.parametrize(
    ("word", "clipped"),
    [
        ("20,000", "20"),
        ("-20000", "20000"),
        ("20000.7", "20000"),
        ("20,000", "000"),
        ("20\u202f000", "000"),
        ("20\u00a0000", "000"),
        ("1e2", "2"),
    ],
)
def test_numeric_strings_must_not_clip_tokens(word, clipped):
    with pytest.raises(ValueError, match="extracted number"):
        observe(f"Vendor limit {word} rows.", claim(regime=None, value=part(clipped)))


def test_separate_prose_claims_cannot_supply_each_others_context():
    with pytest.raises(ValueError, match="one passage"):
        observe(
            "Vendor Grid View supports 100,000. Table View supports 20,000.",
            claim(regime=part("Grid View"), value=part(20000, "Table View supports 20,000")),
        )


@pytest.mark.parametrize("other", ["OtherVendor", "VendorPlus"])
def test_seller_must_be_named_in_the_source_not_only_the_clipped_quote(other):
    text = json.dumps(
        [
            {"company": "Vendor", "mode": "Grid View", "limit": 1_000},
            {"company": other, "mode": "Grid View", "limit": 20_000},
        ]
    )
    c = claim(regime=part("Grid View", ref="json:/1/mode"), value=part(20_000, ref="json:/1/limit"))
    c["subject"] = part("Vendor", ref="json:/1/company")
    with pytest.raises(ValueError, match="seller name cuts"):
        observe(text, c)


@pytest.mark.parametrize(("cell", "quote"), [("null", "null"), ("true", "tru"), ("true", "true")])
def test_json_boolean_cannot_be_inferred_from_null_or_a_clipped_value(cell, quote):
    c = claim(fact=part(False, quote, "json:/flag"))
    c["subject"] = part("Vendor", ref="json:/seller")
    with pytest.raises(ValueError, match="boolean"):
        observe('{"seller":"Vendor","flag":' + cell + "}", c, rule=FLAG)


def test_transposed_records_select_the_correct_vendor_column():
    table = (
        "|Feature|Vendor|Rival|\n|---|---|---|\n|Plan|Grid View|Table View|\n|Rows|20,000|100,000|"
    )
    c = claim(
        regime=part("Grid View", ref="table:1:2:2"), value=part(20000, "20,000", "table:1:3:2")
    )
    c["subject"] = part("Vendor", ref="table:1:1:2")
    assert v.grade(RULE, observe(table, c))["status"] == "match"
    c["fields"]["regime"] = part("Table View", ref="table:1:2:3")
    with pytest.raises(ValueError, match="different rows"):
        observe(table, c)


def test_shared_row_label_requires_an_affirmative_cell_for_this_seller():
    rule = RecordRule.model_validate(
        {
            **LIMIT,
            "schema": {"fact": {"type": "string", "format": "date"}},
            "by": [],
            "expected": {"fact": "2028-08-15"},
        }
    )
    table = "|Feature|Vendor|Rival|\n|---|---|---|\n|Certified until 15 Aug 2028|Yes|Yes|"
    c = claim(fact=part("15 Aug 2028", ref="table:1:2:1"))
    c["subject"] = part("Vendor", ref="table:1:1:2")
    receipt = observe(table, c, rule=rule)
    assert v.grade(rule, receipt)["status"] == "match"
    assert {"ref": "table:1:2:2", "quote": "Yes"} in receipt["claims"][0]["fields"]["fact"][
        "headers"
    ]
    for cell in ("No", "", "Maybe", "Yes, on a different plan"):
        with pytest.raises(ValueError, match="different rows"):
            observe(table.replace("|Yes|Yes|", f"|{cell}|Yes|"), c, rule=rule)


def test_quote_must_cover_the_token_at_the_actual_location():
    with pytest.raises(ValueError, match="extracted number"):
        observe(
            "Vendor Grid View has 20,000,000 rows. Elsewhere 20,000.",
            claim(regime=part("Grid View", "Grid View has 20,000,000 rows"), value=part("20,000")),
        )
    with pytest.raises(ValueError, match="extracted string"):
        observe(
            "Vendor Grid Viewer has 20,000 rows. Elsewhere Grid View.",
            claim(regime=part("Grid View"), value=part(20_000, "Grid Viewer has 20,000 rows")),
        )


def test_record_rejects_mixed_structures_and_numeric_claim_from_rival():
    text = "Vendor Grid View has 15,000 rows.\n\n|Provider|View|Rows|\n|---|---|---|\n|Vendor|Table View|20,000|"
    c = claim(regime=part("Grid View", ref="prose"), value=part(20000, "20,000", "table:1:2:3"))
    c["subject"] = part("Vendor", ref="table:1:2:1")
    with pytest.raises(ValueError, match="prose field"):
        observe(text, c)
    doc = '[{"vendor":"Rival","limit":20000},{"vendor":"Vendor","limit":50000}]'
    c = claim(regime=None, value=part(20000, ref="json:/0/limit"))
    c["subject"] = part("Vendor", ref="buyer:1")
    with pytest.raises(ValueError, match="JSON field naming"):
        observe(doc, c, buyer=["Vendor?"])


def test_document_checks_keep_whole_records_and_filtered_output_is_private():
    from brao.calibration.document_verification import grade_document

    secret = "Vendor Grid View has 20,000 rows. Private receipt."
    data = observe(secret, claim(regime=part("Grid View"), value=part(20000, secret)))
    page = {"chunks": [{"extraction_key": "a"}, {"extraction_key": "b"}]}
    results = {"a": data, "b": data}
    doc = grade_document(RULE.model_copy(update={"scope": ["native"]}), page, results, {})
    assert doc["status"] == "match"
    assert len(doc["claims"]) == 1
    hidden = grade_document(RULE.model_copy(update={"scope": ["filtered"]}), page, results, {})
    assert hidden == {**page, "status": "match"}
    text, c = limit_claim("Grid View", 1234)
    results["b"] = observe(text, c)
    assert grade_document(RULE, page, results, {})["status"] == "ambiguous"
