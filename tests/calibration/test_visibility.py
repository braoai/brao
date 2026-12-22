import math
from dataclasses import asdict, replace

import pytest

from brao.calibration.agreement_plan import panel_design
from brao.calibration.stages import saved_blackbox_plan
from brao.calibration.visibility import inclusion_interval, visibility
from brao.errors import ConfigError
from brao.runners.jobs import plan_jobs
from brao.runners.study import load_study
from brao.storage import open_storage
from brao.storage import schema as t
from tests.runners.test_whitebox_measure import wb_study

__all__ = ["wb_study"]


def store_run(conn, spec, names=(), *, status="done", extraction="extractor"):
    conn.execute(
        t.runs.insert().values(
            **asdict(spec),
            run_key=spec.run_key,
            answer_format="freeform",
            attempt=1,
            status=status,
            extraction=extraction,
            created_at="test",
        )
    )
    for rank, name in enumerate(names, 1):
        conn.execute(t.shortlists.insert().values(run_key=spec.run_key, raw_name=name, rank=rank))


def register(conn, study):
    conn.execute(
        t.experiments.insert().values(
            name=study.cal.experiment.name,
            kind="calibration",
            category=study.cat.category.id,
            created_at="test",
        )
    )


def test_visibility_cli_exact_plan_aliases_empty_and_exclusions(study, monkeypatch):
    design = load_study(study)
    jobs = saved_blackbox_plan(design, "pilot", ["openai"])
    first = [j.spec for j in jobs if j.spec.intent_id == jobs[0].spec.intent_id]
    second = [j.spec for j in jobs if j.spec.intent_id != first[0].intent_id]
    engine, _ = open_storage(design.calibration)
    with engine.begin() as conn:
        register(conn, design)
        store_run(conn, first[0], ["Splunk ES", "Splunk", "Elastic Security", "Azure Sentinel"])
        store_run(conn, first[1], ["Splunk", "Elastic Security", "IBM QRadar", "Azure Sentinel"])
        store_run(conn, first[2], extraction="extractor")
        store_run(conn, first[3], ["Azure Sentinel"], extraction="refused")
        store_run(conn, first[4], ["Azure Sentinel"], extraction="failed")
        store_run(conn, replace(first[5], harness_hash="stale"), ["Azure Sentinel"])
        for spec in second:
            store_run(conn, spec, ["Microsoft Sentinel"], extraction="extractor")
    engine.dispose()
    for env in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    report = visibility(study, "microsoft_sentinel", "pilot", ["openai"])
    items = {case["case"]: case["bb"] for case in report["cases"]}
    partial = items[first[0].intent_id]
    assert (partial["hits"], partial["valid"], partial["planned"]) == (1, 3, 6)
    assert partial["interval"] is None
    assert partial["answers"][0]["rank"] == 3
    assert partial["answers"][1]["rank"] is None
    assert partial["anywhere_hits"] == 2
    assert partial["answers"][0]["returned_count"] == 3
    assert partial["answers"][1]["full_rank"] == 4
    assert partial["outcomes"] == {
        "valid": 3,
        "refused": 1,
        "failed_extraction": 1,
        "not_started": 1,
    }
    complete = items[second[0].intent_id]
    assert complete["inclusion"] == 1
    assert complete["interval"] == pytest.approx((0.05 ** (1 / 6), 1))
    strict = visibility(study, "microsoft_sentinel", "pilot", ["openai"], confidence=95)
    strict_bb = next(r["bb"] for r in strict["cases"] if r["case"] == second[0].intent_id)
    assert strict_bb["interval"] == pytest.approx((0.025 ** (1 / 6), 1))
    assert visibility(study, "microsoft_sentinel", "pilot", ["openai"]) == report
    with pytest.raises(ConfigError, match="unknown vendor ID"):
        visibility(study, "no-such-company", "pilot", None)


def test_saved_agreement_compares_only_equal_slots_and_reports_zero_budget(wb_study):
    study = load_study(wb_study)
    design = panel_design(study, None)
    name, other = design["providers"][:2]
    engine, _ = open_storage(study.calibration)
    with engine.begin() as conn:
        register(conn, study)
        conn.execute(
            t.agreement_plans.insert().values(
                experiment=study.cal.experiment.name,
                plan={
                    "design": design,
                    "round_cap_by_provider": {p: int(p == name) for p in design["providers"]},
                },
            )
        )
        for arm in ("bb", "wb"):
            jobs = plan_jobs(
                study,
                harness=arm,
                phase="agreement",
                providers=[name],
                intents=study.intents[:1],
                repeats=design["formulations"],
            )
            for i, job in enumerate(jobs):
                # One pair exists. Both arms have one additional, different valid slot.
                if (arm, i) not in (("bb", 2), ("wb", 0)):
                    store_run(conn, job.spec, ["Azure Sentinel"] if arm == "bb" or i == 2 else [])
    engine.dispose()
    result = visibility(wb_study, "microsoft_sentinel", "agreement", [name, other], True)
    case = next(i for i in result["cases"] if i["case"] == study.intents[0].id)
    assert result["providers_without_budget"] == [other]
    assert case["bb"]["valid"] == case["wb"]["valid"] == 2
    assert case["bb"]["interval"] is None
    assert case["paired"] == {"valid_pairs": 1, "bb_hits": 1, "wb_hits": 0, "wb_minus_bb_pp": -100}
    pending = next(i for i in result["cases"] if i["case"] != study.intents[0].id)
    assert pending["bb"]["inclusion"] is None
    assert pending["paired"]["wb_minus_bb_pp"] is None


def test_fixed_interval_endpoints_and_heterogeneous_bernoulli_coverage():
    assert inclusion_interval(0, 8) == pytest.approx((0, 1 - 0.05 ** (1 / 8)))
    assert inclusion_interval(3, 10) == pytest.approx(
        tuple(1 - x for x in reversed(inclusion_interval(7, 10)))
    )
    # Exact Poisson-binomial distribution for four probabilities repeated five times.
    probs = [0.02, 0.1, 0.65, 0.94] * 5
    distribution = [1.0]
    for p in probs:
        nxt = [0.0] * (len(distribution) + 1)
        for k, mass in enumerate(distribution):
            nxt[k] += mass * (1 - p)
            nxt[k + 1] += mass * p
        distribution = nxt
    true_mean = sum(probs) / len(probs)
    coverage = math.fsum(
        m
        for k, m in enumerate(distribution)
        if inclusion_interval(k, len(probs))[0] <= true_mean <= inclusion_interval(k, len(probs))[1]
    )
    assert coverage >= 0.90
