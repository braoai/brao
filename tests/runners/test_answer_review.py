# ruff: noqa: F811
"""Exercise offline human review against real portable reports and local model doubles."""

import json
from copy import deepcopy

import pytest
from ruamel.yaml import YAML

from brao.errors import ConfigError
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import baseline_command, experiment  # noqa: F401
from tests.runners.test_graybox_pool import add_scenario
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def export(source, queue):
    result = json.loads(cli("answers", "review", "export", source, "--out", queue))
    doc = json.loads(queue.read_text())
    assert result["replies"] == len(doc["items"])
    for item in doc["items"]:
        assert set(item) == {"id", "question", "answer", "labels", "quote", "note"}
        assert all(v is None for v in item["labels"].values())
    return doc


def apply(source, queue, out, document):
    queue.write_text(json.dumps(document))
    return json.loads(
        cli(
            "answers",
            "review",
            "apply",
            source,
            "--input",
            queue,
            "--out",
            out,
            "--reviewer",
            "Independent reader",
        )
    )


def native_fixture(buyer, kind, tmp_path, *, unknown=True):
    path, root, _calls = buyer
    data = YAML().load(path)
    data["scenarios"]["one"] = [["opening", "r1"], "r2", "decision"]
    data["report"]["hits_at"] = [1, 3]
    YAML().dump(data, path)
    cmd = ["run", "scenarios"] if kind == "routes" else ["enumerate"]
    cli(*cmd, path, "--repeats", 1, "--buyer-mode", "scripted", "--approve-usd", 10)
    report = json.loads(next(root.glob(f"{kind}-*/report.json")).read_text())
    turn = report["rows"][0]["turns"][0]
    if kind == "routes":
        key = turn["run_key"]
        if unknown:
            turn.update(mentioned=None, recommended=None, rank=None)
    else:
        key = turn["key"]
        if unknown:
            turn.update(m=None, r=None)
            report["answers"][key]["rank"] = None
    source = tmp_path / "source.json"
    source.write_text(json.dumps(report))
    return source, key


@pytest.mark.parametrize("kind", ["routes", "orders"])
def test_review_native_reports(buyer, tmp_path, kind):
    source, key = native_fixture(buyer, kind, tmp_path)
    original = source.read_bytes()
    queue, out = tmp_path / "review.json", tmp_path / "reviewed"
    doc = export(source, queue)
    [item] = doc["items"]
    assert key not in queue.read_text()
    assert set(item["labels"]) == {"mentioned", "recommended", "hits@1", "hits@3"}
    item["quote"] = "Splunk"
    item["labels"]["hits@1"] = True
    stats = apply(source, queue, out, doc)
    assert source.read_bytes() == original
    assert (out / "funnel.html").is_file()
    assert stats["resolved"] == dict.fromkeys(item["labels"], 1)
    data = json.loads((out / "report.json").read_text())
    [record] = data["answer_reviews"][-1]["items"]
    assert record["run_key"] == key
    assert record["quote"] == "Splunk"
    assert record["labels"] == {"hits@1": True}
    assert all(record["after"].values())
    info = json.loads(cli("report", "overview", out))
    assert info["answer_reviews"][-1]["reviewer"] == "Independent reader"
    reply = json.loads(cli("report", "answer", out, "--dialogue", 0, "--turn", 1))
    assert reply["rank"] is None
    [review] = reply["answer_reviews"]
    assert review["quote"] == "Splunk"
    assert review["reviewer"] == "Independent reader"
    assert json.loads(cli("report", "answer", out, key))["answer_reviews"] == [review]
    for label in item["labels"]:
        assert reply[label] is True
    if kind == "orders":
        order = data["rows"][0]["order"]
        assert data["cells"][order][0]["hits@1"]["hits"] == 1
        assert data["cells"][order][0]["r"]["hits"] == 1
        assert data["answers"][key]["reviewed_metrics"]["hits@1"]
    else:
        assert data["rows"][0]["turns"][0]["first_mention"] is True
        assert data["rows"][0]["turns"][1]["first_mention"] is False
    assert not export(out, tmp_path / "again.json")["items"]
    with pytest.raises(ConfigError, match="new directory"):
        apply(source, queue, out, doc)
    with pytest.raises(ConfigError, match="different report"):
        apply(out, queue, tmp_path / "stale", doc)


def test_review_rejects_bad_evidence_and_conflicts(buyer, tmp_path):
    source, _ = native_fixture(buyer, "routes", tmp_path)
    queue, out = tmp_path / "review.json", tmp_path / "out"
    doc = export(source, queue)
    [item] = doc["items"]
    bad = []
    for field in ("answer", "question", "id"):
        bad.append({field: "changed"})
    for labels in (
        {"mentioned": "yes"},
        {"hits@1": 1},
        {"hits@1": True, "hits@3": False},
        {"hits@1": True, "recommended": False},
        {"mentioned": False, "recommended": True},
        {"hits@2": True},
    ):
        bad.append({"labels": {**item["labels"], **labels}})
    bad.extend([{"quote": "made up"}, {"quote": " "}, {"labels": item["labels"]}])
    for change in bad:
        edited = deepcopy(doc)
        row = edited["items"][0]
        row["quote"] = "Splunk"
        row["labels"]["recommended"] = True
        row.update(change)
        with pytest.raises(ConfigError):
            apply(source, queue, out, edited)
        assert not out.exists()
    for items in ([], [item, item]):
        with pytest.raises(ConfigError, match="exactly once"):
            apply(source, queue, out, {**doc, "items": items})
    with pytest.raises(ConfigError, match="new review file"):
        export(source, queue)


def test_review_does_not_invent_missing_replies(buyer, tmp_path):
    source, _ = native_fixture(buyer, "routes", tmp_path)
    data = json.loads(source.read_text())
    del data["texts"][data["rows"][0]["turns"][0]["answer_blob"]]
    source.write_text(json.dumps(data))
    assert not export(source, tmp_path / "empty.json")["items"]


def test_review_second_reader_can_only_resolve_remaining_uncertainty(buyer, tmp_path):
    source, key = native_fixture(buyer, "routes", tmp_path)
    queue, out = tmp_path / "review.json", tmp_path / "revision"
    doc = export(source, queue)
    [item] = doc["items"]
    item["quote"] = "Splunk"
    item["labels"]["hits@1"] = False
    stats = apply(source, queue, out, doc)
    assert stats["resolved"] == {"hits@1": 1}
    another, final = tmp_path / "again.json", tmp_path / "second"
    doc = export(out, another)
    [item] = doc["items"]
    assert set(item["labels"]) == {"hits@3", "recommended", "mentioned"}
    item["labels"]["hits@3"] = True
    item["quote"] = "Splunk"
    apply(out, another, final, doc)
    reply = json.loads(cli("report", "answer", final, key))
    assert reply["reviewed_metrics"] == {
        "hits@1": False,
        "hits@3": True,
        "recommended": True,
        "mentioned": True,
    }
    assert len(reply["answer_reviews"]) == 2
    assert reply["answer_reviews"][1]["before"]["hits@1"] is False
    assert not export(final, tmp_path / "done.json")["items"]


def test_review_partial_order_updates_graph_without_entering_the_sample(buyer, tmp_path):
    source, key = native_fixture(buyer, "orders", tmp_path, unknown=False)
    data = json.loads(source.read_text())
    # This start has only graph evidence, so it cannot change the primary cells.
    group = data["question_graph"]["groups"][0]
    node = next(n for n in group["nodes"] if any(a["run_key"] == key for a in n["answers"]))
    partial = deepcopy(next(a for a in node["answers"] if a["run_key"] == key))
    partial.update(run_key="partial", repeat=100, mentioned=None, first_mention=None)
    node["answers"].append(partial)
    source.write_text(json.dumps(data))
    queue, out = tmp_path / "review.json", tmp_path / "revision"
    doc = export(source, queue)
    [item] = [r for r in doc["items"] if "recommended" not in r["labels"]]
    item["quote"] = "Splunk"
    item["labels"]["mentioned"] = True
    apply(source, queue, out, doc)
    revised = json.loads((out / "report.json").read_text())
    assert revised["cells"] == data["cells"]
    assert revised["rows"] == data["rows"]
    reply = json.loads(cli("report", "answer", out, "partial"))
    assert reply["uses"][0]["first_mention"] is True
    assert reply["uses"][0]["mentioned"] is True


def test_review_shared_ab_reply_preserves_known_cutoffs_and_pending_plan(experiment, tmp_path):
    args, _, check, calls, _ = experiment
    cfg = args[args.index("--buyer-check") + 1]
    doc = YAML().load(cfg)
    doc["report"]["hits_at"] = [3, 1]
    YAML().dump(doc, cfg)
    cli(*args, "--pairs", 2, "--metric", "hits@1", "--turn", "final", "--approve-usd", 10)
    before = len(calls)
    path = next(check.out.glob("graybox-ab-openai-*/report.json"))
    data = json.loads(path.read_text())
    panel = data["graybox"]
    panel.pop("fixed_score", None)
    panel["primary_result"].update(decision="Fixed sample pending", difference_interval_pp=None)
    row = data["dialogues"][1]
    turn = row["turns"][-1]
    assert turn["a"]["run_key"] == turn["b"]["run_key"]
    for arm in ("a", "b"):
        turn[arm].update(
            mentioned=True, recommended=True, rank=None, rank_issue="invalid_product_rank"
        )
        turn[arm].update({"hits@1": None, "hits@3": True})
        row["outcomes"]["final"][arm]["hits@1"] = None
    original = tmp_path / "copy.json"
    original.write_text(json.dumps(data))
    queue, out = tmp_path / "review.json", tmp_path / "revision"
    doc = export(original, queue)
    [item] = doc["items"]
    assert item["labels"] == {"hits@1": None}
    item["quote"] = item["answer"]
    item["labels"]["hits@1"] = False
    item["labels"]["recommended"] = False
    with pytest.raises(ConfigError, match="only edit unknown"):
        apply(original, queue, out, doc)
    del item["labels"]["recommended"]
    stats = apply(original, queue, out, doc)
    assert stats["resolved"] == {"hits@1": 1}
    revised = json.loads((out / "report.json").read_text())
    primary = revised["graybox"]["primary_result"]
    assert primary["known"] == 2
    assert primary["decision"] == "Fixed sample pending"
    assert primary["difference_interval_pp"] is None
    assert revised["answer_reviews"][-1]["original_primary"] == panel["primary_result"]
    for arm in ("a", "b"):
        result = json.loads(cli("report", "answer", out, "--pair", 2, "--arm", arm))
        assert result["reviewed_metrics"] == {"hits@1": False}
        assert result["rank"] is None
        assert result["hits@3"]
        assert result["recommended"]
        assert result["answer_reviews"][0]["quote"] == item["answer"]
        assert revised["dialogues"][1]["outcomes"]["final"][arm]["hits@1"] is False
    assert len(calls) == before
    turn["b"]["hits@1"] = True
    original.write_text(json.dumps(data))
    with pytest.raises(ConfigError, match="shared reply"):
        export(original, tmp_path / "conflicting.json")


@pytest.mark.parametrize(
    ("kind", "weighting"), [("agreement", None), ("ab", "equal"), ("ab", "repeats")]
)
def test_review_pooled_pair_preserves_assignment_and_intervals(
    experiment, tmp_path, kind, weighting
):
    args, source, check, calls, _ = experiment
    directory = check.out
    if kind == "agreement":
        args, directory = baseline_command(args, source)
    else:
        args += ["--weighting", weighting]
    add_scenario(source)
    cli(*args, "--scenario", "other", "--pairs", 3, "--approve-usd", 10)
    before = len(calls)
    path = next(directory.glob(f"graybox-{kind}-openai-*/report.json"))
    data = json.loads(path.read_text())
    row = data["dialogues"][0]
    final = row["turns"][-1]
    reply = final["boxes"]["graybox"] if kind == "agreement" else final["b"]
    key = reply["run_key"]
    text = data["texts"][reply["answer_blob"]]
    reply.update(recommended=None, mentioned=None, rank=None)
    for k in data["graybox"]["hits_at"]:
        reply[f"hits@{k}"] = None
    original = tmp_path / "copy.json"
    original.write_text(json.dumps(data))
    queue, out = tmp_path / "review.json", tmp_path / "revision"
    doc = export(original, queue)
    assert key not in queue.read_text()
    [item] = [i for i in doc["items"] if i["answer"] == text and "recommended" in i["labels"]]
    item["quote"] = text
    item["labels"]["mentioned"] = False
    apply(original, queue, out, doc)
    refreshed = json.loads((out / "report.json").read_text())
    assert not len(calls) - before
    for field in ("web", "texts", "verification"):
        assert refreshed.get(field) == data.get(field)
    panel = refreshed["graybox"]
    assert panel["allocation"] == data["graybox"]["allocation"]
    side = "graybox" if kind == "agreement" else "b"
    assert refreshed["dialogues"][0]["outcomes"]["final"][side]["recommended"] is False
    assert not json.loads(
        cli(
            "report",
            "answer",
            out,
            "--pair",
            1,
            "--turn",
            "final",
            "--box" if kind == "agreement" else "--arm",
            side,
        )
    )["recommended"]
    assert panel["by_scenario"]["other"] == data["graybox"]["by_scenario"]["other"]
    chosen = panel["by_scenario"]["region"]["turns"]["final"]
    if kind == "agreement":
        assert "arms" not in chosen
        assert "boxes" in chosen
        assert (
            chosen["native_vs_native"]
            == data["graybox"]["by_scenario"]["region"]["turns"]["final"]["native_vs_native"]
        )
        primary = panel["primary_result"]["by_scenario"]["region"]
        assert primary["known"] == chosen["original_vs_native"]["known"]
        assert chosen["intervals"]["90"]["difference_pp"] == primary["difference_interval_pp"]
    else:
        assert (
            panel["primary_result"]["difference_pp"]
            == panel["turns"]["final"]["variant_vs_original"]["difference_pp"]
        )
        assert panel["by_scenario"]["region"]["weight"] == (0.5 if weighting == "equal" else 2 / 3)
