"""One typed record has a single grade, including when it contains one boolean."""

import pytest
from pydantic import TypeAdapter, ValidationError

from brao.config.verification import RecordRule, VerificationRule

ADAPTER = TypeAdapter(VerificationRule)
BASE = {
    "type": "factual",
    "source": {"url": "https://example.test/limits", "as_of": "2026-12-19"},
}
LIMIT = {
    **BASE,
    "schema": {"regime": {"type": "string"}, "value": {"type": "integer"}},
    "by": ["regime"],
    "expected": {"regime": "Grid View", "value": 20_000},
}


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ({"type": "string", "format": "date"}, "2028-08-15"),
        ({"type": "string", "format": "date-time"}, "2028-08-15T00:00:00Z"),
        ({"type": "integer"}, 0),
        ({"type": "number"}, "1.00240000000000000001"),
        ({"type": "boolean"}, False),
    ],
)
def test_record_round_trip(field, expected):
    rule = ADAPTER.validate_python(
        {**BASE, "schema": {"fact": field}, "expected": {"fact": expected}}
    )
    assert isinstance(rule, RecordRule)
    assert rule.by == []
    data = rule.model_dump(mode="json", exclude_none=True)
    assert data["schema"] == {"fact": field}
    assert data["expected"]["fact"] == expected
    assert ADAPTER.validate_python(data) == rule


def test_record_key_and_scopes():
    rule = ADAPTER.validate_python({**LIMIT, "scope": ["native", "filtered", "answer"]})
    assert rule.by == ["regime"]
    assert rule.scope == ["native", "filtered", "answer"]
    assert rule.attributes["value"].typed("20,000") == 20_000


@pytest.mark.parametrize(
    "change",
    [
        {"schema": {}},
        {"by": ["ghost"]},
        {"by": ["value", "value"]},
        {"by": ["regime", "value"]},
        {"expected": {"value": 20000}},
        {"expected": {**LIMIT["expected"], "plan": "Pro"}},
        {"expected": {"regime": "Grid", "value": False}},
        {"expected": {"regime": False, "value": 0}},
        {"expected": {"regime": "Grid", "value": 1.5}},
        {"expected": {"regime": "Grid", "value": None}},
        {"expected": {"regime": "Grid", "value": "a lot"}},
        {"schema": {**LIMIT["schema"], "value": {"type": "integer", "const": 20000}}},
        {"schema": {**LIMIT["schema"], "value": {"type": "integer", "format": None}}},
        {"schema": {**LIMIT["schema"], "value": {"type": "integer", "description": None}}},
        {"schema": {**LIMIT["schema"], "value": {"type": "integer", "format": "date"}}},
        {"schema": {**LIMIT["schema"], "regime": {"type": "string", "format": "date"}}},
        {"fields": {"other": {"type": "integer"}}},
        {"module": "price"},
        {"type": "sources"},
    ],
)
def test_reject_invalid_record(change):
    with pytest.raises(ValidationError):
        ADAPTER.validate_python({**LIMIT, **change})
