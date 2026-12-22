"""Freeze and fact-check complete visible page versions before any holdout screen."""

from __future__ import annotations

import datetime as dt
import math
import os
import re
import unicodedata
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError
from sqlalchemy import select

from brao.budget.guard import Caps, spent
from brao.calibration.agreement import collection_lock
from brao.calibration.company_check import CompanyCheck, load_check
from brao.calibration.graybox_documents import prepare_documents, snapshot_media, source_url
from brao.calibration.html_review import markdown_review_text, review_html
from brao.calibration.levels import error_probability
from brao.config.base import NonEmptyStr, StrictModel
from brao.config.calibration import MODEL_PREFIXES, CalibrationConfig, extractor_provider
from brao.config.hashing import canonical_json, file_sha256, sha256_hex
from brao.errors import BudgetCapReached, CheckpointRequired, ConfigError
from brao.llm.base import Completion, LLMRefusal
from brao.llm.factory import DEFAULT_KEY_ENV, make_llm
from brao.llm.litellm import VerifierClient, supports_strict_schema
from brao.prompts import read_template, render, template_path, untrusted
from brao.redact import redact
from brao.runners.blackbox.measure import _register
from brao.runners.whitebox.costs import CallBudget, llm_reserve
from brao.storage import open_storage, storage_paths
from brao.storage import schema as t
from brao.storage.db import open_engine
from brao.storage.ledger import Ledger, RunSpec, short_error
from brao.storage.report import save_report
from brao.vendors.match import VendorMatcher
from brao.web.http import public_url

PROPOSAL_TOKENS = 4096
EXTENDED_REVIEW_TOKENS = 16384


def truncated_completion(error: str, output_tokens: int | None) -> bool:
    if error.startswith("answer cut off at max_tokens=") or error in {
        "response incomplete (max_output_tokens)",
        "verifier stopped with length",
    }:
        return True
    # Gemini can return incomplete without a finish reason. Extend only when its reported
    # output used at least 99% of the cap (accounting can differ by a few tokens).
    match = re.fullmatch(r"answer incomplete \(max_output_tokens=(\d+)\)\s*", error)
    return bool(match and output_tokens and 100 * output_tokens >= 99 * int(match[1]))


class Candidate(StrictModel):
    hypothesis: NonEmptyStr
    blocks: list[NonEmptyStr] = Field(min_length=1)

    @property
    def text(self) -> str:
        return "\n\n".join(self.blocks)


class Support(StrictModel):
    fact_id: str
    quote: NonEmptyStr


class Judgment(StrictModel):
    block: int
    entailed: bool
    no_claim: bool
    fact_ids: list[str]
    quotes: list[Support]
    unsupported: str | None


class Review(StrictModel):
    distinct_hypothesis: bool
    permitted_edits: bool
    judgments: list[Judgment]

    def report(self, facts: dict[str, str], limit: int) -> dict[str, Any]:
        """Bound displayed quotes after their full text has passed verification."""
        record = self.model_dump()
        for judgment in record["judgments"]:
            for support in judgment["quotes"]:
                quote = support["quote"]
                if len(quote) > limit:
                    start = facts[support["fact_id"]].index(quote)
                    support["matched_span"] = [start, start + len(quote)]
                    support["quote"] = quote[:limit]
        return record


@dataclass(frozen=True)
class ProposalModel:
    name: str
    model: str
    api_key_env: str


def proposal_model(cal: CalibrationConfig, model: str, *, option: str) -> ProposalModel:
    prefix, _, identifier = model.partition("/")
    name = next(
        (name for name, prefixes in MODEL_PREFIXES.items() if prefix + "/" in prefixes), None
    )
    if not name or not identifier.strip() or any(c.isspace() for c in model):
        raise ConfigError(f"{option} expects a supported provider/model ID")
    # Authoring and review may use credentials even if this model has no buyer runs.
    provider = cal.provider(name) or cal.profiles.get(name)
    if provider is None and option == "--model":
        raise ConfigError("--model must be a priced model from a configured provider")
    return ProposalModel(name, model, provider.api_key_env if provider else DEFAULT_KEY_ENV[prefix])


@dataclass(frozen=True)
class PageCopy:
    url: str
    control: str
    variant: str | None = None
    media: str = "text/plain"


def snapshot(path: Path, *, legacy: bool = False) -> str:
    try:
        # Preserve line endings for new source hashes. Existing plans used
        # universal newlines and must still reproduce those frozen digests.
        text = path.read_text(encoding="utf-8") if legacy else path.read_bytes().decode("utf-8")
    except (UnicodeError, OSError) as exc:
        raise ConfigError(f"cannot read UTF-8 page snapshot {path}: {exc}") from exc
    if not text.strip():
        raise ConfigError(f"empty page snapshot: {path}")
    return text if legacy else redact(text)


def hypothesis_copies(check: CompanyCheck, *, legacy: bool = False) -> list[PageCopy]:
    assert check.hypothesis
    assert check.config.target.hypothesis
    root = check.root.resolve(check.config.target.hypothesis).parent
    copies = []
    for p in sorted(check.hypothesis.pages, key=lambda page: str(public_url(page.url))):
        control = snapshot(root / p.control, legacy=legacy)
        variant = snapshot(root / p.variant, legacy=legacy) if p.variant else None
        media = "text/plain" if legacy else snapshot_media(p.control, control)
        if not legacy and p.variant and variant and snapshot_media(p.variant, variant) != media:
            raise ConfigError(f"control and variant must have the same source format for {p.url}")
        copies.append(PageCopy(str(public_url(p.url)), control, variant, media))
    if not legacy and len({source_url(p.url) for p in copies}) != len(copies):
        raise ConfigError("each hypothesis page needs a distinct normalized graybox URL")
    return copies


def single_insert(control: str, replacement: str) -> str | None:
    """Return one inserted block only when removing its lines restores the whole original."""
    original = control.split("\n")
    proposed = replacement.split("\n")
    extra = len(proposed) - len(original)
    if extra <= 0:
        return None
    start = next((i for i, line in enumerate(original) if proposed[i] != line), len(original))
    if original[start:] != proposed[start + extra :]:
        return None
    added = "\n".join(proposed[start : start + extra])
    return added if added.strip() else None


def html_block_insert(control: str, replacement: str) -> str | None:
    """Detect a whole block inserted between siblings in single-line HTML.

    Two adjacent headings can have the same opening bytes. Back up to the
    tag boundary, then require *all* original bytes on both sides. The usual
    HTML checks still parse the fragment and both documents independently.
    """
    extra = len(replacement) - len(control)
    if extra <= 0:
        return None
    shared = next((i for i, char in enumerate(control) if char != replacement[i]), len(control))
    boundary = re.compile(r"</(?:p|h[1-6]|div|ul|ol|table|section)>(?=<[a-z])", re.I)
    start = max((m.end() for m in boundary.finditer(control) if m.end() <= shared), default=0)
    if not start or control[start:] != replacement[start + extra :]:
        return None
    fragment = replacement[start : start + extra]
    return (
        fragment
        if re.match(r"<(?:p|h[2-4]|ul|ol|table)\b", fragment, re.I) and fragment.endswith(">")
        else None
    )


def json_object(text: str) -> str:
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text.strip(), re.I | re.S)
    return fenced[1] if fenced else text


def eligible_inputs(
    check: CompanyCheck,
    sheet_path: Path,
    *,
    confidence: float | None = None,
    frozen_alpha: float | None = None,
    copies: list[PageCopy] | None = None,
    legacy: bool = False,
) -> dict[str, Any]:
    cfg = check.config
    if check.governance.edits.scope != "full_page":
        raise ConfigError("full-page rewrites require edits.scope: full_page in governance.yaml")
    if check.hypothesis:
        copies = copies or hypothesis_copies(check, legacy=legacy)
        target: dict[str, Any] = {
            "hypothesis_id": check.hypothesis.id,
            "hypothesis": check.hypothesis.proposal,
            "pages": {
                p.url: {
                    "control_sha256": sha256_hex(p.control),
                    **({"draft_sha256": sha256_hex(p.variant)} if p.variant is not None else {}),
                }
                for p in copies
            },
        }
    else:
        assert cfg.target.url
        if VendorMatcher(check.study.pack.vendors).match_url(cfg.target.url) != cfg.target.vendor:
            raise ConfigError("target.url must match the target vendor in the registry")
        try:
            public_url(cfg.target.url)
        except ValueError as exc:
            raise ConfigError(f"invalid target.url: {exc}") from exc
        target = {"url": cfg.target.url}
    if not legacy and copies:
        target["source_media"] = {p.url: p.media for p in copies}
    exp = cfg.experiment
    if exp.providers == "auto" or set(exp.providers) - set(cfg.measurement.providers):
        raise ConfigError("set explicit experiment.providers from measurement.providers")
    if exp.mode != "screen" or exp.forced_exposure_scenario or check.study.cal.web.mode == "replay":
        raise ConfigError("full-page proposals require a natural-exposure live or record screen")
    alpha = exp.familywise_alpha if frozen_alpha is None else frozen_alpha
    if confidence is not None:
        alpha = error_probability(confidence)
        if frozen_alpha is not None and not math.isclose(alpha, frozen_alpha, rel_tol=1e-14):
            raise ConfigError(
                f"The frozen proposal family uses {100 * (1 - frozen_alpha):g}% confidence."
            )
    if not 0 < alpha < 1:
        raise ConfigError("experiment.familywise_alpha must be between 0 and 1")
    # Page review only needs the measured providers. The A/B stage freezes its
    # own replay protocol, so editing a page never needs simulated search settings.
    controls = check.jobs("bb", list(exp.providers))
    return {
        "analysis": {
            "primary": "all-request top-k inclusion",
            "k": check.study.cat.answer.k,
            "familywise_alpha": alpha,
            "test": [i.id for i in check.test],
            "providers": {j.spec.provider: j.spec.harness_hash for j in controls},
            "min_exposed": exp.min_exposed_prefixes.screen,
            "low_exposure_threshold": exp.low_exposure_threshold,
        },
        **target,
        "fact_sheet_sha256": file_sha256(sheet_path),
        "governance_sha256": file_sha256(check.root.resolve(cfg.check.governance)),
    }


def readable(text: str, check: CompanyCheck, *, markdown_source: bool = False) -> bool:
    rules = check.governance.always_reject
    patterns = (*rules.instructions_to_ai, *rules.hidden_text, *rules.urgency)
    if not markdown_source and re.search(r"<[^>]+>|https?://", text, re.I):
        return False
    return not any(re.search(pattern, text, re.I) for pattern in patterns) and not any(
        unicodedata.category(ch) in {"Cf", "Cc"} and ch not in "\n\t" for ch in text
    )


def rejection_reason(
    review: Review, candidate: Candidate, facts: dict[str, str], check: CompanyCheck
) -> str:
    if not review.distinct_hypothesis:
        return "reviewer found a repeated hypothesis"
    if not review.permitted_edits:
        return "changes exceed the permitted edit types"
    if [item.block for item in review.judgments] != list(range(1, len(candidate.blocks) + 1)):
        return "incomplete or unordered block review"
    matcher = VendorMatcher(check.study.pack.vendors)
    rules = check.governance.needs_fact
    for item, block in zip(review.judgments, candidate.blocks, strict=True):
        if item.no_claim and (
            matcher.mentions(block) - {check.config.target.vendor}
            or any(
                re.search(pattern, block, re.I)
                for pattern in (*rules.superlatives, *rules.social_proof)
            )
        ):
            return f"block {item.block}: protected claim lacks evidence"
        if not item.entailed or item.unsupported or item.no_claim != (not item.fact_ids):
            return f"block {item.block}: unsupported claim"
        if set(item.fact_ids) != {q.fact_id for q in item.quotes}:
            return f"block {item.block}: quoted facts differ from cited fact IDs"
        if any(q.quote not in facts.get(q.fact_id, "") for q in item.quotes):
            return f"block {item.block}: evidence quote failed verification"
    return "" if any(j.fact_ids for j in review.judgments) else "page has no supported claims"


async def completion(
    ledger: Ledger,
    budget: CallBudget,
    check: CompanyCheck,
    provider: ProposalModel,
    role: str,
    idx: int,
    prompt: str,
    tokens: int,
    schema: dict[str, Any] | None = None,
) -> tuple[str, str]:
    study = check.study
    model = provider.model
    request_text = prompt + canonical_json(schema) if schema is not None else prompt
    spec = RunSpec(
        study.cal.experiment.name,
        "propose",
        study.cat.category.id,
        provider.name,
        role,
        # A longer review retry is an attempt on the same proposed page.
        sha256_hex(canonical_json([model, request_text, PROPOSAL_TOKENS])),
        "page",
        0,
        idx,
    )
    if not await ledger.plan([spec]):
        with ledger.engine.connect() as conn:
            digest, version = conn.execute(
                select(t.runs.c.answer_blob, t.runs.c.model_version).where(
                    t.runs.c.run_key == spec.run_key
                )
            ).one()
        return ledger.blobs.get(digest).decode(), version
    status = (await ledger.attempts([spec])).get(spec.run_key)
    if status and status[1] >= 3:
        raise ConfigError(f"{role} for variant-{idx} exhausted three attempts")
    estimate = llm_reserve(study.pricing, model, request_text, tokens)
    budget.ensure(provider.name, estimate)
    if not os.environ.get(provider.api_key_env):
        raise ConfigError(f"missing key in {provider.api_key_env}")
    handle = await ledger.start(spec)
    try:
        prompt_blob = await handle.blob(prompt, "text/plain")
        await handle.event(
            "proposal.request",
            role=role,
            model=model,
            prompt_blob=prompt_blob,
            max_tokens=tokens,
            response_schema_blob=await handle.blob(canonical_json(schema), "application/json")
            if schema is not None
            else None,
        )

        async def invoke() -> Completion:
            if schema is not None:
                return await VerifierClient(provider, strict=True).extract(prompt, schema, tokens)
            llm = make_llm(model, provider.api_key_env, fallbacks=False)
            return await llm.complete(prompt, model=model, max_tokens=tokens)

        result = await budget.call(
            handle,
            estimate,
            model,
            invoke,
            lambda r: r.usage,
        )
        await handle.finish([], extraction=role, answer=result.text, model_version=result.model)
        return result.text, result.model
    except LLMRefusal:
        await handle.finish([], extraction="refused", answer="", model_version=model)
        return "", model
    except Exception as exc:
        await handle.fail(short_error(str(exc)))
        raise


async def propose(
    path: Path,
    page: Path | None,
    model: str | None,
    variants: int,
    *,
    review_model: str | None = None,
    review_max_tokens: int | None = None,
    confidence: float | None = None,
    dry_run: bool = False,
    approve_usd: float | None = None,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    check = load_check(path)
    with nullcontext() if dry_run else collection_lock(check.study):
        return await _propose(
            check,
            page,
            model,
            variants,
            dry_run,
            approve_usd,
            echo,
            confidence,
            review_model,
            review_max_tokens,
        )


async def _propose(
    check: CompanyCheck,
    page: Path | None,
    model: str | None,
    variants: int,
    dry_run: bool,
    approve_usd: float | None,
    echo: Callable[[str], None],
    confidence: float | None,
    review_model: str | None,
    review_max_tokens: int | None,
) -> dict[str, Any]:
    study, cfg = check.study, check.config
    sheet, sheet_path = check.confirmed_facts()
    prior = check.saved("proposal-design")
    legacy = bool(prior and "source_media" not in prior)
    hypothesis = check.hypothesis
    if hypothesis:
        if page is not None or variants != 1:
            raise ConfigError("target.hypothesis defines its own pages and one edited arm")
        copies = hypothesis_copies(check, legacy=legacy)
    else:
        if page is None:
            raise ConfigError("supply the original with --page or configure target.hypothesis")
        assert cfg.target.url
        text = snapshot(page, legacy=legacy)
        copies = (
            [PageCopy(cfg.target.url, text.strip())]
            if legacy
            else [PageCopy(cfg.target.url, text, media=snapshot_media(page, text))]
        )
    for copy in copies:
        if copy.media == "text/html" and copy.variant is None:
            raise ConfigError(
                f"supply an HTML variant via target.hypothesis for {copy.url}. "
                "The author generates plain text."
            )
    sources = eligible_inputs(
        check,
        sheet_path,
        confidence=confidence,
        frozen_alpha=prior["analysis"]["familywise_alpha"] if prior else None,
        copies=copies,
        legacy=legacy,
    )
    if variants < 1 or variants > cfg.experiment.max_variants:
        raise ConfigError(f"choose 1 through {cfg.experiment.max_variants} variants")
    generate = any(copy.variant is None for copy in copies)
    if prior:
        model = model or prior["model"]
        review_model = review_model or prior["judge"]
        if review_max_tokens is None:
            review_max_tokens = prior.get("review_max_tokens")
    author = proposal_model(study.cal, model, option="--model") if model is not None else None
    if generate and author is None:
        raise ConfigError("--model is required to generate a missing page variant")
    if review_model is None:
        if author is None or author.name not in study.cal.roles:
            raise ConfigError("provide --review-model to fact-check the page variants")
        review_model = extractor_provider(study.cal, author.name).model
    judge = proposal_model(study.cal, review_model, option="--review-model")
    if generate and author is not None and author.name == judge.name:
        raise ConfigError("--review-model must use a different provider from the authoring --model")
    facts = {f.id: f.scoped_statement for f in sheet.facts if f.meets is not False}
    if not facts:
        raise ConfigError("no eligible confirmed facts")
    settings = check.config.check
    author_template = read_template(
        template_path("propose_variants", check.root.path, settings.proposal_prompt)
    )
    judge_template = read_template(
        template_path("entailment_check", check.root.path, settings.review_prompt)
    )
    test_ids = {i.id for i in check.test}
    briefs = [i.texts[0] for i in check.cases if i.id not in test_ids]
    originals = {p.url: p.control for p in copies}
    inserts = {}
    compact_html = not prior or prior.get("html_review") == "visible-copy-v2"
    for copy in copies:
        if copy.variant is not None:
            added = single_insert(copy.control, copy.variant)
            if added is None and compact_html and copy.media == "text/html":
                added = html_block_insert(copy.control, copy.variant)
            if added is not None:
                inserts[copy.url] = added
    design = sources | {
        "method": "named-page-hypothesis-v1" if hypothesis else "full-page-family-v1",
        "requested": variants,
        "model": model,
        "judge": judge.model,
        "original_sha256": sha256_hex(
            canonical_json(originals) if hypothesis else copies[0].control
        ),
        "author_prompt": sha256_hex(author_template),
        "judge_prompt": sha256_hex(judge_template),
        "dev_briefs_sha256": sha256_hex(canonical_json(briefs)),
    }
    if inserts:
        design["supplied_insert_review"] = "whole-page-context-v1"
    if any(p.media == "text/html" for p in copies):
        design["html_review"] = "visible-copy-v2" if compact_html else "visible-copy-v1"
    if review_max_tokens is not None:
        if review_max_tokens < 1:
            raise ConfigError("--review-max-tokens must be positive")
        design["review_max_tokens"] = review_max_tokens
    # Resume with the same response contract as the saved requests.
    schema = None
    review_schema = Review.model_json_schema()
    if prior is None or "review_format" in prior:
        mode = (
            prior["review_format"]
            if prior
            else ("native_schema" if supports_strict_schema(judge.model) else "prompt_schema")
        )
        design["review_format"] = mode
        design["review_schema_sha256"] = sha256_hex(canonical_json(review_schema))
        if mode == "native_schema":
            schema = review_schema
    # A previous review may have bound the provider IDs to a different harness.
    # bind_panel still checks the native model, cases and vendor registry.
    if prior and prior["analysis"]["providers"].keys() == design["analysis"]["providers"].keys():
        design["analysis"]["providers"] = prior["analysis"]["providers"]
    check.bind_panel(save=False)
    check.bind("proposal-design", design, save=False)
    previous = check.saved("proposals")
    if previous is not None:
        echo(f"Frozen family: {len(previous['accepted'])}/{variants} variants passed review.")
        if not dry_run:
            save_report(check.out / "proposals.json", previous)
        return previous
    if check.saved("page-test") is not None:
        raise ConfigError("a page screen has already started; use a new check.name")
    models_to_price = [judge.model]
    if generate:
        assert author is not None
        models_to_price.append(author.model)
    problems = study.pricing.problems(
        [("llm", model_id) for model_id in models_to_price], today=dt.datetime.now(dt.UTC).date()
    )
    if problems:
        raise ConfigError("; ".join(problems))
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen: list[str] = []
    allowed = ", ".join(check.governance.edits.allowed_types)

    def author_prompt(copy: PageCopy) -> str:
        prompt = render(
            author_template,
            {
                "page_outline": untrusted("page", copy.control),
                "fact_sheet": untrusted("facts", canonical_json(facts)),
                "diagnosis": untrusted(
                    "development", canonical_json({"briefs": briefs, "earlier": seen})
                ),
                "allowed_edit_types": allowed,
                "max_variants": "1",
            },
        )
        if hypothesis:
            prompt += (
                "\nImplement this same study hypothesis on the indicated page. "
                "Choose changes for this page in the context of the whole set.\n"
                + untrusted(
                    "study",
                    canonical_json(
                        {
                            "hypothesis": hypothesis.proposal,
                            "page": copy.url,
                            "pages": list(originals),
                        }
                    ),
                )
            )
        return prompt

    html_text = {
        p.url: review_html(p.url, p.control, p.variant, inserts.get(p.url), check.governance)
        for p in copies
        if p.media == "text/html" and p.variant is not None
    }
    if not legacy:
        # Fail before paying a reviewer for a document graybox cannot read.
        prepared = prepare_documents(
            originals,
            {p.url: p.variant for p in copies if p.variant is not None},
            {p.url: p.media for p in copies},
            study.cal.web.fetcher.max_bytes,
        )
        for url, versions in prepared.items():
            if (
                "variant" in versions
                and versions["original"].extracted == versions["variant"].extracted
            ):
                echo(
                    f"{url} · No difference after extraction. Check the visible edit before review."
                )

    def reviewed_text(copy: PageCopy, replacement: str) -> str:
        visible = html_text.get(copy.url)
        return visible.reviewed if visible else inserts.get(copy.url, replacement)

    def supplied_blocks(copy: PageCopy) -> list[str]:
        assert copy.variant is not None
        text = reviewed_text(copy, copy.variant)
        return [s for s in text.split("\n") if s.strip()]

    def review_prompt(copy: PageCopy, candidate: Candidate) -> str:
        visible = html_text.get(copy.url)
        guide = render(
            judge_template,
            {
                "facts": canonical_json(facts),
                "sentence": "See the numbered blocks in the candidate.",
            },
        )
        return (
            guide
            + (
                "\nMark permitted_edits false if the rewrite does not implement the specified "
                "hypothesis for this page."
                if hypothesis
                else ""
            )
            + "\nApply the above rule separately to every numbered block, in the "
            "context of the whole proposed page. Return a single JSON object with "
            "distinct_hypothesis (different from all earlier hypotheses), permitted_edits "
            "(only allowed edit types, relative to the original) and judgments (one object "
            "in the specified format per block with its integer block number starting at 1).\n"
            + (
                "Both distinct_hypothesis and permitted_edits must be JSON booleans. "
                "If there are no earlier hypotheses, distinct_hypothesis is true.\n"
                if "review_format" in design
                else ""
            )
            + (
                "Return exactly this schema: " + canonical_json(review_schema) + "\n"
                if design.get("review_format") == "prompt_schema"
                else ""
            )
            + (
                "Only the numbered lines were added. Read them in their location in the "
                "proposed page. Mark permitted_edits false if their placement changes the "
                "meaning or attribution of an existing claim or introduces an unsupported "
                "implication. Judge the added factual claims against the confirmed facts.\n"
                if copy.url in inserts
                else ""
            )
            + untrusted(
                "data",
                canonical_json(
                    {
                        "allowed": allowed,
                        "original": visible.original if visible else copy.control,
                        **(
                            {"proposed_page": visible.variant if visible else copy.variant}
                            if copy.url in inserts or visible
                            else {}
                        ),
                        **({"page": copy.url, "pages": list(originals)} if hypothesis else {}),
                        "earlier": seen,
                        "hypothesis": candidate.hypothesis,
                        "blocks": list(enumerate(candidate.blocks, 1)),
                    }
                ),
            )
        )

    starting = check.saved("proposal-design") is None
    tasks = copies if hypothesis else copies * variants
    remaining = {
        "author": {i for i, p in enumerate(tasks, 1) if p.variant is None},
        "review": set(range(1, len(tasks) + 1)),
    }
    extended_reviews: set[int] = set()
    exhausted: set[tuple[str, int]] = set()
    if not starting:
        read = open_engine(storage_paths(study.calibration).db, read_only=True)
        try:
            with read.connect() as conn:
                usage = (
                    select(t.costs.c.output_tokens)
                    .where(
                        t.costs.c.run_key == t.runs.c.run_key,
                        t.costs.c.attempt == t.runs.c.attempt,
                        t.costs.c.kind == "llm",
                    )
                    .order_by(t.costs.c.output_tokens.desc())
                    .limit(1)
                    .scalar_subquery()
                )
                was_extended = (
                    select(t.events.c.span_id)
                    .where(
                        t.events.c.run_key == t.runs.c.run_key,
                        t.events.c.name == "proposal.request",
                        t.events.c.attributes["max_tokens"].as_integer() == EXTENDED_REVIEW_TOKENS,
                    )
                    .exists()
                )
                rows = conn.execute(
                    select(
                        t.runs.c.harness,
                        t.runs.c.repeat_idx,
                        t.runs.c.status,
                        t.runs.c.error,
                        t.runs.c.attempt,
                        usage,
                        was_extended,
                    ).where(
                        t.runs.c.experiment == study.cal.experiment.name,
                        t.runs.c.phase == "propose",
                    )
                )
                for role, idx, status, error, attempt, used, extended in rows:
                    if status == "done":
                        remaining[role].discard(idx)
                    elif attempt >= 3:
                        exhausted.add((role, idx))
                        remaining[role].discard(idx)
                        if role == "author":
                            remaining["review"].discard(idx)
                    elif (
                        role == "review"
                        and review_max_tokens is None
                        and (
                            extended
                            or (status == "failed" and truncated_completion(error or "", used))
                        )
                    ):
                        extended_reviews.add(idx)
        finally:
            read.dispose()
    estimate = 0.0

    def review_tokens(idx: int) -> int:
        return review_max_tokens or (
            EXTENDED_REVIEW_TOKENS if idx in extended_reviews else PROPOSAL_TOKENS
        )

    for i in remaining["author"]:
        assert author is not None
        estimate += llm_reserve(
            study.pricing, author.model, author_prompt(tasks[i - 1]), PROPOSAL_TOKENS
        )
    for i in remaining["review"]:
        copy = tasks[i - 1]
        preview = Candidate(
            hypothesis=hypothesis.proposal if hypothesis else "Reorder",
            blocks=supplied_blocks(copy) if copy.variant is not None else [copy.control],
        )
        estimate += llm_reserve(
            study.pricing,
            judge.model,
            review_prompt(copy, preview) + (canonical_json(schema) if schema is not None else ""),
            review_tokens(i),
        )
    if extended_reviews:
        echo(
            f"Resuming {len(extended_reviews)} truncated factual review(s) "
            f"with a {EXTENDED_REVIEW_TOKENS}-token output limit."
        )
    label = f"{variants} hypotheses by {model}" if not hypothesis else hypothesis.id
    echo(
        f"{label}, factual review by {judge.model}. "
        f"Up to {sum(map(len, remaining.values()))} calls remaining, forecast ${estimate:.4f}."
    )
    if hypothesis:
        echo(f"{hypothesis.id} · {hypothesis.proposal}")
        for copy in copies:
            operation = "review supplied variant" if copy.variant else "generate and review"
            echo(f"  {copy.url} · {operation}")
    if dry_run:
        return {"estimated_usd": estimate}
    engine, blobs = open_storage(study.calibration)
    try:
        already = spent(engine, study.cal.experiment.name)
        if already.unpriced:
            raise ConfigError("the check has unpriced costs")
        cap = approve_usd if approve_usd is not None else cfg.budget.confirm_above_usd
        if starting and estimate > cfg.budget.usd_total - already.total:
            raise BudgetCapReached("proposal forecast exceeds the remaining check budget")
        if starting and estimate > cap:
            shown = math.ceil(estimate * 100) / 100
            raise CheckpointRequired(f"approve proposal forecast with --approve-usd {shown:.2f}")
        if estimate and already.total >= cfg.budget.usd_total:
            raise BudgetCapReached("check budget exhausted")
        budget = CallBudget(Caps(cfg.budget.usd_total, cfg.budget.usd_per_provider, cap), already)
        async with Ledger(engine, blobs, study.pricing) as ledger:
            await _register(ledger, study)
            check.bind_panel(save=True)
            check.bind("proposal-design", design, save=True)
            for idx, copy in enumerate(tasks, 1):
                arm = f"variant-{idx}"
                identity: dict[str, Any] = {"url": copy.url} if hypothesis else {"id": arm}
                if ("author", idx) in exhausted:
                    rejected.append(
                        {
                            **identity,
                            "outcome": "unavailable",
                            "reason": "author unavailable after three attempts",
                        }
                    )
                    continue
                if copy.variant is None:
                    assert author is not None
                    raw, served = await completion(
                        ledger,
                        budget,
                        check,
                        author,
                        "author",
                        idx,
                        author_prompt(copy),
                        PROPOSAL_TOKENS,
                    )
                    try:
                        candidate = Candidate.model_validate_json(json_object(raw), strict=True)
                    except ValidationError:
                        rejected.append(
                            identity | {"reason": "invalid author output", "author": served}
                        )
                        continue
                    if hypothesis:
                        candidate = candidate.model_copy(update={"hypothesis": hypothesis.proposal})
                    replacement = candidate.text
                else:
                    assert hypothesis
                    served = "supplied"
                    replacement = copy.variant
                    candidate = Candidate(
                        hypothesis=hypothesis.proposal,
                        blocks=supplied_blocks(copy),
                    )
                reason = ""
                normalized = " ".join(replacement.casefold().split())
                previous_texts = [copy.control]
                if not hypothesis:
                    previous_texts.extend(v["text"] for v in accepted)
                review_text = reviewed_text(copy, replacement)
                if not legacy:
                    review_text = review_text.replace("\r\n", "\n").replace("\r", "\n")
                if copy.media == "text/markdown":
                    # The buyer receives Markdown verbatim, including titles and
                    # reference definitions that disappear from rendered words.
                    if not readable(review_text, check, markdown_source=True):
                        review_text = ""
                    else:
                        review_text = (
                            markdown_review_text(
                                copy.url, copy.control, replacement, review_text, check.governance
                            )
                            or ""
                        )
                if not legacy and len(replacement.encode()) > study.cal.web.fetcher.max_bytes:
                    reason = "replacement exceeds fetcher.max_bytes"
                elif (
                    not review_text
                    or not readable(review_text, check)
                    or not readable(candidate.hypothesis, check)
                ):
                    reason = "violates visible-text governance"
                elif any(normalized == " ".join(s.casefold().split()) for s in previous_texts) or (
                    candidate.hypothesis.casefold() in [h.casefold() for h in seen]
                ):
                    reason = "duplicate hypothesis, original or variant"
                entry: dict[str, Any] = {
                    **identity,
                    "hypothesis": candidate.hypothesis,
                    "author": served,
                }
                if copy.url in inserts:
                    entry["reviewed_insertion"] = inserts[copy.url]
                if ("review", idx) in exhausted:
                    reason = "factual review unavailable after three attempts"
                    entry.update(outcome="unavailable", judge=judge.model)
                if not reason:
                    result, version = await completion(
                        ledger,
                        budget,
                        check,
                        judge,
                        "review",
                        idx,
                        review_prompt(copy, candidate),
                        review_tokens(idx),
                        schema=schema,
                    )
                    entry["judge"] = version
                    try:
                        review = Review.model_validate_json(json_object(result), strict=True)
                        reason = rejection_reason(review, candidate, facts, check)
                        if not reason:
                            accepted.append(
                                entry
                                | {
                                    "text": replacement,
                                    "sha256": sha256_hex(replacement),
                                    "review": review.report(
                                        facts, check.governance.untrusted_content.max_quote_chars
                                    ),
                                }
                            )
                    except ValidationError as exc:
                        reason = "invalid factual review"
                        entry["format_errors"] = [
                            {"field": list(e["loc"]), "error": e["type"]} for e in exc.errors()
                        ]
                if not hypothesis:
                    seen.append(candidate.hypothesis)
                if reason:
                    rejected.append(entry | {"reason": reason})
        if hypothesis:
            pages = {p["url"]: p for p in accepted}
            entry = {"id": "variant", "hypothesis": hypothesis.proposal, "pages": pages}
            if rejected:
                entry.update(reason="One or more pages failed review", rejected_pages=rejected)
                accepted, rejected = [], [entry]
            else:
                entry["sha256"] = sha256_hex(
                    canonical_json({u: p["sha256"] for u, p in pages.items()})
                )
                accepted = [entry]
            base: dict[str, Any] = {"originals": originals}
        else:
            base = {"original": copies[0].control}
        family = design | base | {"accepted": accepted, "rejected": rejected}
        check.bind("proposals", family, save=True)
        save_report(check.out / "proposals.json", family)
        echo(
            f"Frozen {len(accepted)}/{variants} reviewed variants; {len(rejected)} rejected. "
            f"Saved {check.out / 'proposals.json'}"
        )
        return family
    finally:
        engine.dispose()
