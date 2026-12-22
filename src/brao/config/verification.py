"""Seller-supplied reference values for post-collection answer verification."""

from datetime import date
from decimal import Decimal
from typing import Annotated, Any, ClassVar, Literal, Self

from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationInfo,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from brao.config.base import DistinctList, HttpUrl, Id, NonEmptyStr, StrictModel, distinct
from brao.config.locales import DEFAULT
from brao.config.normalization import UnresolvedValue, Value, normalized
from brao.config.numbers import decimal_value

ReadAt = Literal["module_answer", "final_answer", "each_answer"]
Numeric = StrictInt | Annotated[StrictFloat, Field(allow_inf_nan=False)]
Scalar = StrictBool | StrictStr | Numeric
Length = Annotated[StrictInt, Field(ge=0)]
Omitted = SkipJsonSchema[None]


class _Localized(StrictModel):
    """Keep the study locale on the rule, never in the seller's field schema."""

    _locale: str = PrivateAttr(default=DEFAULT)

    def model_post_init(self, context: Any) -> None:
        self._locale = (context or {}).get("locale", DEFAULT)

    @property
    def locale(self) -> str:
        return self._locale


class RecordField(_Localized):
    """Neutral extraction schema. The reference stays with the local grader."""

    type: Literal["integer", "number", "string", "boolean"]
    format: Literal["date", "date-time"] | Omitted = None
    description: NonEmptyStr | Omitted = None

    @model_validator(mode="after")
    def valid_format(self) -> Self:
        if any(getattr(self, key) is None for key in self.model_fields_set):
            raise ValueError("omit unused field constraints instead of setting them to null")
        if self.format and self.type != "string":
            raise ValueError("date and date-time formats require type string")
        return self

    def normalize(self, value: Value) -> Value:
        return normalized(value, self.type, self.format, locale=self.locale)

    def typed(self, value: Value) -> Value:
        result = self.normalize(value)
        # In Python False == 0. Never let a flag stand in for a count or vice versa.
        if not Draft202012Validator({"type": self.type}).is_valid(result):
            raise UnresolvedValue("type_mismatch", f"Expected a value of type {self.type}.")
        return result


class FieldSchema(RecordField):
    """Supported scalar assertions from JSON Schema 2020-12."""

    const: Scalar | Omitted = None
    eq: Scalar | Omitted = None
    enum: Annotated[list[Scalar], Field(min_length=1)] | Omitted = None
    minimum: Numeric | Omitted = None
    maximum: Numeric | Omitted = None
    exclusiveMinimum: Numeric | Omitted = None
    exclusiveMaximum: Numeric | Omitted = None
    minLength: Length | Omitted = None
    maxLength: Length | Omitted = None

    def constraints(self) -> dict[str, Any]:
        schema = self.model_dump(exclude_none=True, exclude={"description"})
        if "eq" in schema:
            schema["const"] = schema.pop("eq")
        return schema

    def _validation_schema(self) -> dict[str, Any]:
        schema = self.constraints()
        if "const" in schema:
            schema["const"] = self.normalize(schema["const"])
        if "enum" in schema:
            schema["enum"] = [self.normalize(v) for v in schema["enum"]]
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if key in schema:
                schema[key] = Decimal(str(schema[key]))
        return schema

    def violation(self, value: Value) -> str | None:
        error = next(Draft202012Validator(self._validation_schema()).iter_errors(value), None)
        return str(error.message) if error else None

    @model_validator(mode="after")
    def valid_constraints(self) -> Self:
        if self.const is not None and self.eq is not None:
            raise ValueError("choose const or its shorthand eq")
        schema = self._validation_schema()
        bounds = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
        if bounds.intersection(schema) and self.type not in ("number", "integer"):
            raise ValueError("numeric bounds require type number or integer")
        if {"minLength", "maxLength"}.intersection(schema) and self.type != "string":
            raise ValueError("length bounds require type string")
        if (
            self.minLength is not None
            and self.maxLength is not None
            and self.minLength > self.maxLength
        ):
            raise ValueError("minLength exceeds maxLength")
        for lower in ("minimum", "exclusiveMinimum"):
            for upper in ("maximum", "exclusiveMaximum"):
                if (
                    lower in schema
                    and upper in schema
                    and (
                        schema[lower] > schema[upper]
                        or (
                            schema[lower] == schema[upper]
                            and (lower == "exclusiveMinimum" or upper == "exclusiveMaximum")
                        )
                    )
                ):
                    raise ValueError("numeric bounds exclude every value")
        validator = Draft202012Validator(schema)
        if "const" in schema and not validator.is_valid(schema["const"]):
            raise ValueError("const does not satisfy the field schema")
        if self.enum is not None:
            typed = Draft202012Validator({"type": self.type})
            if not all(typed.is_valid(v) for v in schema["enum"]):
                raise ValueError("enum values must match the declared type")
            if not any(validator.is_valid(v) for v in schema["enum"]):
                raise ValueError("no enum value satisfies the field schema")
        return self


class ReferenceSource(StrictModel):
    url: HttpUrl
    as_of: date
    excerpt: NonEmptyStr | None = None
    fact_id: Id | None = None


def _read_decimal(value: Any, info: ValidationInfo) -> Any:
    locale = (info.context or {}).get("locale", DEFAULT)
    if isinstance(value, str) and (parsed := decimal_value(value, locale=locale)) is not None:
        return parsed
    return value


Amount = Annotated[Decimal, Field(allow_inf_nan=False), BeforeValidator(_read_decimal)]


class Quantity(StrictModel):
    value: Amount
    unit: NonEmptyStr


class PriceBasis(Quantity):
    value: Annotated[Decimal, Field(gt=0, allow_inf_nan=False), BeforeValidator(_read_decimal)]


class Price(StrictModel):
    amount: Annotated[Decimal, Field(ge=0, allow_inf_nan=False), BeforeValidator(_read_decimal)]
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    period: Literal["month", "year", "week", "day", "one_time"] | Omitted = None
    per: PriceBasis | Omitted = None


FactScope = Literal["native", "raw", "extracted", "delivered", "filtered", "answer"]
SourceScope = Literal["source", "requested", "returned", "linked"]


class Rule(_Localized):
    type: Literal["factual"]
    scope: DistinctList[FactScope] = Field(
        default=["answer"],
        json_schema_extra={"uniqueItems": True},
        description="Check the named source at each document stage or the assistant answer.",
    )
    claim: NonEmptyStr | None = None
    source: ReferenceSource


class PriceRule(Rule):
    module: Literal["price"]
    expected: Price


class QuantityRule(Rule):
    module: Literal["quantity"]
    expected: Quantity


class FieldsRule(Rule):
    fields: Annotated[dict[Id, FieldSchema], Field(min_length=1)]


class RecordRule(Rule):
    """One fact per assertion, optionally selected by a tuple of context fields."""

    model_config = ConfigDict(serialize_by_alias=True)
    module: ClassVar[Literal["record"]] = "record"
    attributes: dict[Id, RecordField] = Field(alias="schema", min_length=1)
    by: list[Id] = Field(
        default_factory=list,
        json_schema_extra={"uniqueItems": True},
        description="Select the applicable assertion by these fields before comparing its values.",
    )
    expected: dict[Id, Scalar] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_record(self) -> Self:
        distinct(self.by)
        if unknown := set(self.by) - self.attributes.keys():
            raise ValueError(f"by contains unknown schema fields {sorted(unknown)}")
        if len(self.by) == len(self.attributes):
            raise ValueError("by must leave at least one field to compare")
        if keys := self.expected.keys() ^ self.attributes.keys():
            raise ValueError(f"expected and schema must have the same fields, check {sorted(keys)}")
        for key, field in self.attributes.items():
            try:
                field.typed(self.expected[key])
            except UnresolvedValue as exc:
                raise ValueError(f"expected.{key} does not match schema: {exc}") from exc
        return self


class FieldCheck(Rule):
    """One independently extracted and graded property of a fields rule."""

    module: Literal["field"] = "field"
    field: Id
    expected: FieldSchema

    @property
    def locale(self) -> str:
        # A fields rule is split into independent checks after YAML validation.
        return self.expected.locale


class PageRule(StrictModel):
    any_of: DistinctList[HttpUrl] = Field(
        description="One matching page satisfies the check for that event.",
        json_schema_extra={"uniqueItems": True},
    )

    @model_validator(mode="after")
    def valid_pages(self) -> Self:
        from brao.web.urls import page_url

        pages = {page_url(url) for url in self.any_of}
        if None in pages or len(pages) != len(self.any_of):
            raise ValueError("any_of must contain distinct HTTP(S) pages without credentials")
        return self


class CitationRule(PageRule):
    """Legacy answer-link rule for saved studies."""

    type: Literal["citations"]


class SourcesRule(PageRule):
    type: Literal["sources"]
    scope: DistinctList[SourceScope] = Field(
        default=["linked"],
        json_schema_extra={"uniqueItems": True},
        description="Check each selected URL event independently, using saved web evidence.",
    )


class GatedFinal(StrictModel):
    at: Literal["final_turn"]
    when_asked: Id = Field(description="Question module that the buyer must actually have asked.")


VerificationRule = PriceRule | QuantityRule | FieldsRule | RecordRule | CitationRule | SourcesRule
FactCheck = PriceRule | QuantityRule | FieldCheck | RecordRule
Check = FactCheck | CitationRule | SourcesRule
VerificationSchedule = Literal["each_turn", "final_turn"] | GatedFinal
