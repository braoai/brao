"""Post-response extraction (§0, §13): another provider reads every freeform answer.

The buyer agent is never asked for JSON. Only this extractor returns a machine-readable shortlist.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from brao.answer.discovery import parse_discovery
from brao.answer.mentions import MentionTarget, response_object, source_passages
from brao.answer.products import read_products
from brao.answer.shortlist import shortlist_names
from brao.budget.pricing import Usage
from brao.llm.base import LLM, LLMError, ProviderUnavailable
from brao.prompts import placeholders, render, untrusted
from brao.redact import redact

MAX_TOKENS = 2000  # the extractor reasons a little (effort low) before a short JSON answer


@dataclass(frozen=True)
class Extraction:
    names: list[str] | None  # None means no complete, grounded shortlist.
    method: str  # extractor | partial (valid seller only) | failed
    model: str | None
    usage: tuple[Usage, ...]
    cost_unknown: bool = False
    error: str | None = None
    unavailable_provider: str | None = None
    response: str | None = None
    vendor_observations: list[dict[str, Any]] | None = None
    company_mention: dict[str, Any] | None = None
    mention_issue: str | None = None
    product_grade: dict[str, Any] | None = None


def _object(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": list(fields)}


def contextual_schema(discovery: bool) -> dict[str, Any]:
    text = {"type": "string"}
    roles = ["recommended", "mentioned", "ruled_out"]
    item = (
        _object(name=text, outcome={"type": "string", "enum": roles})
        if discovery
        else _object(vendor=text, rank={"type": "integer"})
    )
    return _object(
        **{
            "vendors" if discovery else "shortlist": {"type": "array", "items": item},
            "company_mention": _object(
                role={"type": "string", "enum": [*roles, "absent", "unclear"]},
                source={"type": "integer", "minimum": 0},
            ),
        }
    )


def _product_criteria(template: str) -> str:
    """Keep category rules and both placeholders, wherever the example occurs."""
    lines = []
    for line in template.splitlines():
        if not placeholders(line) and re.match(
            r'^\s*(?:-\s*)?(?:(?:return|output)\b.*\bjson\b|\{\s*"(?:shortlist|vendors)"'
            r"|(?:if .*|return )\bempty (?:vendors )?list\b)",
            line,
            re.I,
        ):
            continue
        lines.append(line)
    return "\n".join(lines)


def extraction_prompt(
    answer: str,
    template: str,
    category: str,
    target: MentionTarget | None,
    *,
    discovery: bool,
) -> str:
    if target and not target.legacy:
        context: dict[str, Any] = {"measured": target.name}
        if target.product_version == 7:
            # Give the model the original prose, never a preselected list of
            # matches. Entity resolution happens only after extraction.
            lines = source_passages(answer)
            context["attributes"] = {
                k: values[0]
                for k, values in target.entities.by_name[target.name].attributes.items()
            }
        else:
            passages = target.index.scan(answer)
            lines = passages.lines
            candidates = passages.candidates()
            context["candidates"] = candidates
            if target.product_version >= 4:
                context["vendor_ids"] = {
                    name: target.index.vendor_ids[name]
                    for name in sorted({target.name, *candidates})
                    if name in target.index.vendor_ids
                }
        source = "\n".join(f"[{i}] {s}" for i, s in enumerate(lines, 1))
        criteria = _product_criteria(template)
        prompt = render(criteria, {"category": category, "answer": untrusted("answer", source)})
        return (
            "Use the following category guidance only to identify purchase options and "
            "what qualifies for the recommended role. Ignore its output format and "
            "include other roles in the products array even when no option qualifies.\n\n"
            + prompt.rstrip()
            + "\n\n"
            + target.instruction
            + (
                "\nMeasured entity:\n"
                if target.product_version == 7
                else "\nRegistry matches by passage number:\n"
            )
            + json.dumps(context, ensure_ascii=False)
            + "\nRequired output schema:\n"
            + json.dumps(target.product_schema)
        )
    source = (
        "\n".join(f"[{i}] {s}" for i, s in enumerate(source_passages(answer), 1))
        if target
        else answer
    )
    prompt = render(template, {"category": category, "answer": untrusted("answer", source)})
    if target:
        prompt += target.instruction
        # A category template may illustrate only its vendor list. Give both tasks one contract.
        prompt += "\nRequired output schema:\n" + json.dumps(contextual_schema(discovery))
    return prompt


async def extract(
    answer: str,
    *,
    category_name: str,
    template: str,
    llm: LLM,
    model: str,
    discovery: bool = False,
    mention_target: MentionTarget | None = None,
) -> Extraction:
    """Extract all recommendations, even if the buyer agent spontaneously wrote JSON."""
    # The answer may quote fetched pages: it goes in as data, inside <answer> tags.
    prompt = extraction_prompt(answer, template, category_name, mention_target, discovery=discovery)
    try:
        structured = getattr(llm, "complete_json", None)
        if mention_target and structured is not None:
            completion = await structured(
                prompt,
                schema=contextual_schema(discovery)
                if mention_target.legacy
                else mention_target.product_schema,
                model=model,
                max_tokens=MAX_TOKENS,
                effort="low",
            )
        else:
            completion = await llm.complete(
                prompt, model=model, max_tokens=MAX_TOKENS, effort="low"
            )
    except LLMError as exc:
        return Extraction(
            None,
            "failed",
            model,
            exc.usage,
            cost_unknown=exc.cost_unknown,
            error=str(exc),
            unavailable_provider=exc.provider if isinstance(exc, ProviderUnavailable) else None,
        )
    except Exception as exc:
        # The buyer already answered. An extractor/SDK bug must not cause another buyer call.
        return Extraction(
            None,
            "failed",
            model,
            (),
            cost_unknown=True,
            error=redact(f"{type(exc).__name__}: {exc}"),
        )
    observations = None
    obj = response_object(completion.text)
    if mention_target and not mention_target.legacy:
        products = read_products(obj, answer, mention_target)
        return Extraction(
            products.names,
            "extractor"
            if products.names is not None
            else "partial"
            if products.grade
            else "failed",
            completion.model,
            completion.usage,
            cost_unknown=not completion.usage,
            error=products.issue if products.names is None else None,
            response=completion.text,
            vendor_observations=products.vendors if discovery else None,
            company_mention=products.evidence,
            mention_issue=products.mention_issue,
            product_grade=products.grade,
        )
    if discovery:
        observations = parse_discovery(completion.text, answer)
        names = (
            [v["name"] for v in observations if v["outcome"] == "recommended"]
            if observations is not None
            else None
        )
    else:
        names = shortlist_names(obj)
    mention, issue = (
        mention_target.validate_evidence(obj, answer) if mention_target else (None, None)
    )
    return Extraction(
        names,
        "extractor" if names is not None else "failed",
        completion.model,
        completion.usage,
        cost_unknown=not completion.usage,
        error="extractor returned no valid vendor list" if names is None else None,
        response=completion.text,
        vendor_observations=observations,
        company_mention=mention,
        mention_issue=issue,
    )
