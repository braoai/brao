"""Follow a scripted or adaptive path from the seller's modules or a survey."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from brao.answer.mentions import mention_history, mentioned
from brao.calibration.branch_collection import recover_extraction
from brao.calibration.buyer_tree import Box, DialogueRunner, Tree
from brao.calibration.company_check import collection_stage
from brao.calibration.dialogue_observations import stage_cost
from brao.calibration.order_catalog import OrderCatalog, catalog
from brao.category.dialogues import BuyerTurn
from brao.category.mentioned_competitors import Ending, MentionedComparison
from brao.category.scenario_policy import (
    CLOSING,
    CONTINUE,
    SCENARIO_METHOD,
    STOP,
    SurveyPaths,
    draw,
    survey_journey,
)
from brao.config.briefs import (
    BriefStudy,
    DecisionModule,
    FixedComparisonModule,
    MentionedComparisonModule,
    SurveyModule,
    TextModule,
)
from brao.config.hashing import canonical_json, sha256_hex
from brao.errors import ConfigError
from brao.runners.study import Study
from brao.runners.whitebox.forks import DialoguePage
from brao.storage import schema as tables
from brao.storage.ledger import Ledger
from brao.vendors.match import VendorMatcher
from brao.vendors.names import normalize_name

Record = dict[str, Any]


@dataclass
class ScenarioCatalog(OrderCatalog):
    closings: dict[str, BuyerTurn]
    company_name: str
    verification_specs: Record
    labels: dict[str, str]
    scenario_labels: dict[str, str]


def mentioned_policy(
    cfg: BriefStudy, module: MentionedComparisonModule, company: str
) -> MentionedComparison:
    return MentionedComparison.from_branch(
        module,
        company,
        tuple(x.name for x in cfg.competitors if x.main_competitor),
        tuple((normalize_name(alias), x.name) for x in cfg.competitors for alias in x.aliases),
        fallback="decision" if module.fallback_module else "stop",
    )


def scenario_catalog(
    cfg: BriefStudy,
    study: Study,
    provider: str,
    box: Box,
    brief: str | None,
    competitor: str | None,
    selected: list[str] | None,
    survey: SurveyPaths | None,
    frozen_surveys: Record | None = None,
    *,
    buyer_mode: str | None = "adaptive",
    saved_only: bool = False,
) -> ScenarioCatalog:
    if brief and brief != cfg.control:
        raise ConfigError(f"this study uses the scenario catalog for {cfg.control}")
    if competitor:
        raise ConfigError("select the scenario whose comparison module names this competitor")
    ids = list(dict.fromkeys(key.removeprefix(cfg.control + "/") for key in selected or []))
    if survey:
        if ids or survey.study != cfg.name:
            raise ConfigError("use the survey from this study without a named scenario selection")
        ids = ["survey"]
    elif not ids:
        ids = cfg.default_scenarios
    if not survey and any(key not in cfg.scenarios for key in ids):
        raise ConfigError("select a scenario from: " + ", ".join(cfg.scenarios))
    scope = sha256_hex(canonical_json([cfg.control, sorted(ids), bool(survey)]))[:16]
    stage, mode = collection_stage(
        study, f"routes-{provider}-{box}-{scope}", buyer_mode, saved_only=saved_only
    )
    c = catalog(
        cfg.model_copy(update={"buyer_mode": mode}),
        study,
        provider,
        box,
        cfg.control,
        None,
        None,
        prefer_separate=True,
        allow_single=True,
        panel=cfg.panel(cfg.control),
    )
    end = c.endpoints[0]
    template = study.buyer_turns[end]
    groups: dict[str, list[str]] = {}
    priorities: dict[str, list[str]] = {}
    endings: dict[str, str] = {}
    contexts: dict[str, str] = {}
    survey_modules = {}
    terminal_ids: set[str] = set()

    def add_survey(snapshot: SurveyPaths) -> None:
        if snapshot.study != cfg.name:
            raise ConfigError(f"survey belongs to {snapshot.study}, expected {cfg.name}")
        for path in snapshot.paths:
            for key in path.topics:
                if key not in cfg.modules or not isinstance(cfg.module(key), TextModule):
                    raise ConfigError(f"unknown survey topic {key!r}")
                groups[key] = [key]
            if path.ending not in ("stop", "continue"):
                terminal_ids.add(path.ending)

    if survey:
        add_survey(survey)
    else:
        for key in ids:
            messages, ending = cfg.assignment(key)
            priorities[key] = ["+".join(group) for group in messages]
            context = []
            contains_survey = False
            for group in messages:
                group_key = group[0]
                part = cfg.modules[group_key]
                if not isinstance(part, SurveyModule):
                    groups["+".join(group)] = group
                    context.append(cfg.message(group))
                    continue
                contains_survey = True
                if group_key not in survey_modules:
                    if frozen_surveys is not None:
                        if group_key not in frozen_surveys:
                            raise ConfigError(f"{key}: {group_key} differs from the frozen survey")
                        snapshot = SurveyPaths.model_validate(frozen_surveys[group_key])
                    else:
                        snapshot = SurveyPaths.load(Path(part.survey))
                    add_survey(snapshot)
                    survey_modules[group_key] = snapshot.model_dump()
                topics = {t for row in survey_modules[group_key]["paths"] for t in row["topics"]}
                duplicates = topics.intersection(k for g in messages for k in g)
                if duplicates:
                    raise ConfigError(
                        f"{key}: {min(duplicates)} occurs inside and outside the survey"
                    )
                context.extend(cfg.message([topic]) for topic in sorted(topics))
            endings[key] = ending
            contexts[key] = " ".join(context) if contains_survey else cfg.context(key)
        terminal_ids.update(endings.values())
    company = next(v.name for v in study.pack.vendors.vendors if v.id == cfg.company)
    matcher = VendorMatcher(study.pack.vendors)
    closings = {}
    for key in sorted(terminal_ids - {"stop"}):
        module = cfg.modules.get(key)
        if isinstance(module, FixedComparisonModule):
            if matcher.vendor_id(module.competitor) == cfg.company:
                raise ConfigError(f"{key}: choose a competitor other than {company}")
            closing = replace(template, text=module.question, competitor=module.competitor)
        elif isinstance(module, MentionedComparisonModule):
            fallback = module.fallback_module
            policy = mentioned_policy(cfg, module, company)
            closing = replace(
                template,
                text=cfg.message([fallback]) if fallback else "",
                mentioned_comparison=policy,
            )
        elif isinstance(module, DecisionModule):
            closing = replace(template, text=module.question, general_closing=True)
        else:
            raise ConfigError(
                f"unknown closing module {key!r}; use a module with selection or stop"
            )
        closings["@" + key] = closing
    design = {
        **c.design,
        "method": SCENARIO_METHOD,
        "scenario_ids": ids,
        "priorities": priorities,
        "scenario_endings": endings,
        "scenario_contexts": contexts,
        "closing_parts": {
            key[1:]: {
                "question": turn.text,
                "competitor": turn.competitor,
                "option_order": "seeded_per_start"
                if turn.competitor or turn.mentioned_comparison
                else None,
                "rule": turn.mentioned_comparison.snapshot(adaptive=False)
                if turn.mentioned_comparison
                else None,
                "fallback_module": module.fallback_module
                if isinstance((module := cfg.modules[key[1:]]), MentionedComparisonModule)
                else None,
            }
            for key, turn in closings.items()
        },
        "survey": survey.model_dump() if survey else None,
        **(
            {"survey_routing": "required-observed-continuation-v1"}
            if survey or survey_modules
            else {}
        ),
        **({"survey_modules": survey_modules} if survey_modules else {}),
        "questions": {key: cfg.message(members) for key, members in groups.items()},
        "module_groups": groups,
        "opening": "",
        "decision": cfg.message([decision]) if (decision := cfg.default_decision) else "",
    }
    design["topic_templates"] = design.pop("reviewed_dialogues")
    # Standalone closing rules are already frozen in closing_parts. A decision joined
    # to a topic shares its question text and also needs its type frozen on resume.
    embedded = {
        key: "decision"
        for members in groups.values()
        for key in members
        if isinstance(cfg.modules[key], DecisionModule)
    }
    if embedded:
        design["module_selections"] = embedded
    for key in ("order_catalog", "possible_orders", "orders", "layout"):
        design.pop(key)
    c = replace(
        c,
        tree=Tree.compile(study, [end], shared=False),
        orders=[tuple(groups) if survey else tuple(priorities[k]) for k in ids],
        endpoints=[end],
        stage=stage,
        design=design,
    )
    used = {k for members in groups.values() for k in members} | terminal_ids
    used.update(
        part["fallback_module"]
        for part in design["closing_parts"].values()
        if part["fallback_module"]
    )
    from brao.calibration.answer_verification import rules_for

    verification_specs = rules_for(cfg, used)
    return ScenarioCatalog(
        **vars(c),
        closings=closings,
        company_name=company,
        verification_specs=verification_specs,
        labels={
            **{key: " + ".join(cfg.label(m) for m in members) for key, members in groups.items()},
            **{key: cfg.label(key) for key in survey_modules},
        },
        scenario_labels={
            key: title for key, title in cfg.scenario_labels.items() if not survey and key in ids
        },
    )


def describe_routes(
    design: Record, echo: Callable[[str], None], labels: dict[str, str] | None = None
) -> None:
    for name, priority in design["priorities"].items():
        title = f"{labels[name]} ({name})" if labels and name in labels else name
        echo(f"{title}: " + " → ".join(priority))
        for i, key in enumerate(priority):
            if snapshot := design.get("survey_modules", {}).get(key):
                total = sum(p["count"] for p in snapshot["paths"])
                echo(
                    f"  Survey {key}: {total} complete responses, "
                    f"{snapshot['incomplete_responses']} incomplete"
                )
            else:
                echo(("  Follow-up: " if i else "  Opening: ") + design["questions"][key])
        ending = design["scenario_endings"][name]
        if ending != "stop" and any(k in design.get("survey_modules", {}) for k in priority):
            echo(
                f"  Closing module after survey completion: {ending} "
                "(unless the survey ends the dialogue)"
            )
            continue
        echo(
            "  Ends after the last reply."
            if ending == "stop"
            else f"  Closing module: {ending} (automatic)"
        )
    for key, part in design["closing_parts"].items():
        if policy := part["rule"]:
            echo(f"{key} · Conditional named closing: {policy['question']}")
            echo("  Required evidence: " + json.dumps(policy["conditions"]))
            rival_priority = " → ".join(policy["priority"]) or "none"
            echo(f"  Priority among eligible rivals: {rival_priority}")
            echo(
                "  If unmet: "
                + (
                    part["question"]
                    if policy["fallback"] == "decision"
                    else "stop after the last reply"
                )
            )
        else:
            echo(
                f"{key} · "
                + (
                    f"Named closing with {part['competitor']}: "
                    if part["competitor"]
                    else "Open closing: "
                )
                + part["question"]
            )
        if part["option_order"]:
            echo("  Option order is drawn separately for each start.")


async def observe_scenario(
    path: Path,
    c: ScenarioCatalog,
    ledger: Ledger,
    start: int,
    index: int,
    cfg: BriefStudy,
    remaining: Callable[[], float],
    price: float,
    echo: Callable[[str], None],
    *,
    collect: bool,
    page: DialoguePage | None = None,
    extraction_only: bool = False,
    repair_competitors: bool = False,
    retry_closing: Record | None = None,
) -> Record | None:
    base = c.tree.study
    tree = replace(
        c.tree,
        study=replace(base, buyer_turns=dict(base.buyer_turns)),
        children=dict(c.tree.children),
    )
    walk = DialogueRunner(
        tree,
        ledger,
        c.provider,
        c.box,
        c.mode,
        c.stage,
        start,
        c.selector,
        cfg.selector_max_tokens,
        remaining,
        checkpoint_selector=True,
        count_redundant_final=c.design["recommendation_endpoint"] == "last_substantive",
        page=page,
    )
    endpoint = base.buyer_turns[c.endpoints[0]]
    slots = c.tree.paths[endpoint.id]
    template = base.buyer_turns[slots[0]]
    design = c.design
    assigned = design["scenario_ids"][index]
    # A paired study already paid for this exact path. Replay its recorded
    # modules, including adaptive skips and survey draws, without reselecting.
    frozen = retry_closing["turns"] if retry_closing else []
    repair_pending = False
    if retry_closing and retry_closing["scenario"] != assigned:
        raise ConfigError("the saved closing belongs to a different scenario")
    journey = survey_journey(design, assigned)
    priority = journey.before if journey else design["priorities"][assigned]
    terminal = "@" + (journey.ending if journey else design["scenario_endings"][assigned])
    possible = {terminal}
    if journey:
        possible.update("@" + r.ending for r in journey.snapshot.paths)
    evidence = next(
        (
            t.mentioned_comparison
            for k, t in c.closings.items()
            if k in possible and t.mentioned_comparison
        ),
        None,
    )
    template = replace(template, mentioned_comparison=evidence)
    walk.uses_mentioned_comparisons = evidence is not None or bool(design.get("control_scenario"))
    prefix: list[str] = []
    rejected: set[str] = set()
    history: list[dict[str, str]] = []
    answers: list[Record] = []
    mentioned_before: bool | None = False
    named_by_buyer = False
    routing: list[Record] = []
    section = "before" if journey else "manual"
    local_prefix: list[str] = []

    def enter_survey() -> dict[str, int]:
        nonlocal section
        assert journey is not None
        section = "survey"
        return journey.snapshot.continuations([])

    def resolve(choice: str) -> str:
        nonlocal section, priority
        if choice == CONTINUE:
            assert journey is not None
            section, priority = "after", journey.after
            return priority[0] if priority else terminal
        return choice

    if retry_closing:
        token = frozen[0]["topic"]
        routing = list(retry_closing["routing"])
    elif journey and not priority:
        token = resolve(draw(enter_survey(), design["seed"], start, []))
    else:
        token = priority[0] if priority else terminal
    outcome_turn = None
    reason = "unknown"
    closing: Record | None = None
    failed_turn: Record | None = None

    def record_progress() -> None:
        if retry_closing:
            # Keep the entire saved prefix until the replacement receipt is
            # ready. Individual extractions and buyer.ending are durable already.
            return
        progress = {
            "scenario": assigned,
            "actual_path": list(prefix),
            "turns": list(answers),
            "routing": list(routing),
            "end_reason": "pending",
            "outcome_turn": None,
            "ending": closing,
        }
        entry = tables.dialogue_starts
        insert = sqlite_insert(entry).values(
            experiment=cfg.name, stage=c.stage, start=start, observation=progress
        )
        with ledger.engine.begin() as writer:
            writer.execute(
                insert.on_conflict_do_update(
                    index_elements=["experiment", "stage", "start"],
                    set_={"observation": insert.excluded.observation},
                )
            )

    def prepare_slot(i: int, key: str) -> str:
        slot = slots[i]
        final = key in c.closings
        source = c.closings[key] if final else template
        if not final:
            walk.endings.pop(slot, None)
        turn = replace(
            source,
            index=i,
            final=final,
            discover_vendors=bool(design.get("control_scenario")),
            text=source.text if final else design["questions"][key],
        )
        tree.study.buyer_turns[slot] = turn
        tree.study = replace(
            tree.study,
            intents=[
                replace(x, texts=[turn.text]) if x.id == slot else x for x in tree.study.intents
            ],
        )
        walk.jobs[slot] = replace(walk.jobs[slot], prompt=turn.text)
        if final and source.competitor:
            ending = Ending.named(
                turn.text,
                {
                    cfg.company: c.company_name,
                    walk.matcher.vendor_id(source.competitor): source.competitor,
                },
                seed=design["seed"],
                endpoint=slot,
                repeat=start,
                eligible=(source.competitor,),
            )
            walk.endings[slot] = ending
            walk.jobs[slot] = replace(walk.jobs[slot], prompt=ending.question or turn.text)
        elif final and turn.mentioned_comparison:
            if i:
                tree.children[slots[i - 1]] = [slot]
                walk.prepare_children(slots[i - 1])
            else:
                ending = turn.mentioned_comparison.resolve(
                    [],
                    walk.matcher,
                    seed=design["seed"],
                    endpoint=slot,
                    repeat=start,
                    open_question=turn.text,
                )
                walk.endings[slot] = ending
                walk.jobs[slot] = replace(walk.jobs[slot], prompt=ending.question or turn.text)
        return slot

    while True:
        if token == STOP:
            reason = "survey_stop" if section == "survey" else "scenario_stop"
            break
        i = len(answers)
        node = prepare_slot(i, token)
        job = walk.jobs[node]
        if token in c.closings:
            ending = walk.endings.get(node)
            closing = (
                ending.record()
                if ending
                else {
                    "kind": "named" if c.closings[token].competitor else "open",
                    "question": job.prompt,
                }
            )
            closing["part"] = token[1:]
            if ending is not None and ending.question is None:
                reason = (
                    "comparison_conditions_unmet" if ending.kind == "stop" else "unknown_closing"
                )
                break
        module_keys = [token[1:]] if token in c.closings else design["module_groups"][token]
        if token in c.closings and closing and closing["kind"] == "open":
            fallback = design["closing_parts"][token[1:]]["fallback_module"]
            if fallback:
                module_keys = [fallback]
        saved = walk.read(job.spec)
        if i < len(frozen):
            previous = frozen[i]
            if (
                not saved
                or saved.text is None
                or previous["run_key"] != job.spec.run_key
                or previous["answer_blob"] != saved.row.answer_blob
                or previous["prompt"] != job.prompt
            ):
                raise ConfigError(f"restore the saved native reply for pair {start}, turn {i + 1}")
        if not extraction_only and collect and (not saved or saved.retryable(tree.study)):
            await walk.collect_level(path, [node], price, echo)
        reply = walk.read(job.spec)
        if not reply or reply.text is None:
            if not reply or not reply.settled(tree.study):
                if extraction_only:
                    record_progress()
                return None
            reason = "provider_failure"
            failed_turn = {
                "node": node,
                "topic": CLOSING if token in c.closings else token,
                "modules": module_keys,
                "prompt": job.prompt,
                "run_key": job.spec.run_key,
                "answer_blob": None,
                "mentioned": None,
                "recommended": None,
                "rank": None,
                "company_named_by_buyer": named_by_buyer
                or cfg.company in walk.matcher.mentions(job.prompt),
            }
            break
        if (
            saved
            and collect
            and not (page and node in page.shared_nodes)
            and (
                reply.metrics(cfg.company)["recommended"] is None
                or (design.get("control_scenario") and reply.vendors is None)
                or (i < len(frozen) and reply.vendors is None)
                or (
                    repair_competitors
                    and (reply.product_grade or {}).get("competitor_issue")
                    and tree.study.vendor_role_template(job.spec.intent_id)
                )
                or (tree.study.mention_target and reply.mention_evidence is None)
            )
        ):
            reply, settled = await recover_extraction(walk, job, reply, collect=True)
            repair_pending |= not settled
        assert reply.text is not None
        walk.replies[node] = reply
        if token not in c.closings:
            prefix.append(token)
            if section == "survey":
                local_prefix.append(token)
        metrics = reply.metrics(cfg.company)
        seen = mentioned(
            reply.text,
            cfg.company,
            walk.matcher,
            tree.study.mention_target,
            reply.mention_evidence,
            recommended=metrics["recommended"] is True,
        )
        first, mentioned_before = mention_history(mentioned_before, seen)
        named_by_buyer |= cfg.company in walk.matcher.mentions(job.prompt)
        answers.append(
            {
                "node": node,
                "topic": CLOSING if token in c.closings else token,
                "modules": module_keys,
                "prompt": job.prompt,
                "run_key": reply.row.run_key,
                "answer_blob": reply.row.answer_blob,
                **({"vendors": reply.vendors} if design.get("control_scenario") else {}),
                **metrics,
                "mentioned": seen,
                **({"mention_evidence": reply.mention_evidence} if base.mention_target else {}),
                "first_mention": first,
                "company_named_by_buyer": named_by_buyer,
            }
        )
        history.extend(
            ({"role": "user", "content": job.prompt}, {"role": "assistant", "content": reply.text})
        )
        if not saved:
            record_progress()
        if token in c.closings:
            reason, outcome_turn = "closing_answer", len(answers)
            break
        if retry_closing:
            token = (
                frozen[i + 1]["topic"]
                if i + 1 < len(frozen)
                else "@" + retry_closing["ending"]["part"]
            )
            continue
        if section == "survey":
            assert journey is not None
            raw = journey.snapshot.continuations(local_prefix)
        else:
            raw = {k: 1 for k in priority if k not in prefix and k not in rejected}
            if not raw:
                raw = enter_survey() if section == "before" else {terminal: 1}
        in_survey = section == "survey"
        # If every remaining prelude question is skipped, choose the survey opening
        # against this same reply. Both sets share one checkpointed selector call.
        survey_openings = (
            journey.snapshot.continuations([]) if journey and section == "before" else {}
        )
        weights = {k: v for k, v in (raw | survey_openings).items() if k not in rejected}
        ids: dict[str, str] = {}
        eligible: set[str] = set()
        for key in weights:
            # A script accepts every scheduled question. Survey frequencies
            # and evidence-based closing conditions still apply in both modes.
            if c.mode == "scripted" or key in (STOP, CONTINUE) or key in c.closings:
                eligible.add(key)
            else:
                alias = "candidate/" + key
                tree.study.buyer_turns[alias] = template
                walk.jobs[alias] = replace(job, prompt=design["questions"][key])
                ids[key] = alias
        decision: Record = {}
        if ids:
            allowed = await walk.select(
                job,
                history,
                design["scenario_contexts"].get(assigned, design["buyer_brief"]),
                collect and not extraction_only,
                list(ids.values()),
            )
            decision = walk.routing[node]
            if decision["status"] == "unknown":
                if node not in walk.terminal_selectors:
                    if extraction_only:
                        record_progress()
                    return None
                reason = "selector_failure"
                routing.append({**decision, "prefix": list(prefix), "choice": None})
                break
            eligible.update(k for k, alias in ids.items() if alias in allowed)
            rejected.update(k for k in raw if k in ids and k not in eligible)
        filtered = {k: v for k, v in raw.items() if k in eligible}
        if section == "before" and not filtered:
            raw = enter_survey()
            in_survey = True
            filtered = {k: v for k, v in raw.items() if k in eligible}
            rejected.update(k for k in raw if k in ids and k not in eligible)
        required = False
        drawn = None
        if in_survey:
            assert journey is not None
            required = not filtered and not journey.snapshot.permits_stop
            if filtered or required:
                drawn = draw(raw if required else filtered, design["seed"], start, local_prefix)
            choice = resolve(drawn) if drawn is not None else None
        elif filtered:
            choice = next(iter(filtered))
        else:
            choice = terminal
            filtered[terminal] = 1
        routing.append(
            {
                "parent_reply": job.spec.run_key,
                "prefix": list(prefix),
                "source_counts": raw if in_survey else None,
                **(
                    {"survey_choice": drawn, "survey_prefix": list(local_prefix)}
                    if in_survey
                    else {}
                ),
                **({"required_continuation": True} if required else {}),
                "eligible": list(filtered),
                "choice": choice,
                "excluded": [k for k in raw if k not in eligible],
                "reasons": {k: decision["reasons"][alias] for k, alias in ids.items()},
                "selector": decision.get("run_key"),
            }
        )
        if choice is None:
            reason = "no_suitable_continuation"
            break
        if collect:
            record_progress()
        token = choice
    if reason in {
        "survey_stop",
        "scenario_stop",
        "no_suitable_continuation",
        "comparison_conditions_unmet",
    }:
        outcome_turn = len(answers) or None
    recovery: Record = {}
    if retry_closing:
        # Keep the original inconclusive checks alongside the resolved ending.
        recovery["original_ending"] = retry_closing.get("original_ending", retry_closing["ending"])
        if reason == "unknown_closing" and not repair_pending:
            recovery["closing_recovery_exhausted"] = True
    return {
        "scenario": assigned,
        "actual_path": prefix,
        "turns": answers,
        "routing": routing,
        "end_reason": reason,
        "outcome_turn": outcome_turn,
        "ending": closing,
        **recovery,
        **({"failed_turn": failed_turn} if failed_turn else {}),
        "cost_usd": stage_cost(ledger.engine, cfg.name, c.stage, start),
    }


def recovery_targets(
    receipts: dict[int, Record],
    allocations: dict[int, Record],
    records: dict[str, Record],
    size: int,
    selected: set[int],
) -> list[Record]:
    """Only existing assignments may be finished in a recovery invocation."""
    from brao.calibration.branch_recovery import network_failure

    assignments = {
        wave * size + offset: order
        for wave, allocation in allocations.items()
        for offset, order in enumerate(allocation["orders"])
    }
    if selected - assignments.keys():
        raise ConfigError("--dialogue must refer to an admitted start in this collection")
    by_start: dict[int, list[Record]] = {}
    for step in records.values():
        by_start.setdefault(step["repeat_idx"], []).append(step)
    targets = []
    for start, order in assignments.items():
        if selected and start not in selected:
            continue
        row = receipts.get(start, {})
        reason = row.get("end_reason", "pending")
        steps = by_start.get(start, [])
        network = {
            s["run_key"]: s["attempt"] + 1
            for s in steps
            if s["status"] == "failed" and network_failure(s["error"] or "")
        }
        missing = [
            a["run_key"]
            for a in row.get("turns", [])
            if a["mentioned"] is None
            or a["recommended"] is None
            or ("vendors" in a and a["vendors"] is None)
            or (reason == "unknown_closing" and a.get("competitor_issue"))
        ]
        if (
            reason == "pending"
            or reason in ("provider_failure", "selector_failure", "unknown_closing")
            or missing
        ):
            targets.append(
                {
                    "dialogue_id": start,
                    "assignment": order,
                    "status": reason,
                    "saved_replies": len(row.get("turns", [])),
                    "missing_labels": missing,
                    "network_retries": network,
                    "eligible": reason == "pending"
                    or bool(network)
                    or bool(missing)
                    or any(s["extraction"] == "failed" for s in steps),
                }
            )
    return targets
