"""Agent queries use the same starts, denominators, signed bounds and receipts as the report."""

import json
from itertools import permutations

import pytest

from brao.calibration.funnel_graph import graph_snapshot
from brao.calibration.order_report import write_order_report
from brao.calibration.order_snapshot import from_order_report
from brao.category.dialogues import ALL_PERMUTATIONS
from brao.category.mentioned_competitors import MENTIONED_METHOD, MentionedComparison
from brao.cli import main
from tests.conftest import REPO_ROOT

ARCHIVED_PROTOTYPE = REPO_ROOT / "docs/prototypes/resend-funnel.html"
LOOKUP = "support_delivery_lookup"
COPY = "editable_copy"
DELIVERY = "transactional_delivery"


@pytest.fixture
def query(capsys):
    def call(command, source, *args):
        code = main(["report", command, str(source), *args])
        streams = capsys.readouterr()
        assert code == 0, streams.err
        output = json.loads(streams.out)
        assert output["schema"] == "brao.funnel-query.v1"
        return output

    return call


@pytest.fixture(scope="module")
def order_funnel(tmp_path_factory):
    out = tmp_path_factory.mktemp("order_funnel")
    source = out / "orders_report.json"
    report = native_report()
    report["model"] = "openai/example-answer-model"
    orders = list(permutations((LOOKUP, COPY, DELIVERY)))
    policy = MentionedComparison("Acme", "Which of {options}?", 2, (), ()).snapshot()
    report["design"].update(
        orders=orders,
        layout="1,1,1",
        endpoints=[str(i) for i in range(len(orders))],
        confidence=90,
        mentioned_comparisons={"buyer": policy},
        reviewed_dialogues={str(i): [*order, "Choose?"] for i, order in enumerate(orders)},
    )
    starts = [
        ("named", 1),
        ("named", 2),
        ("open", None),
        ("named", 3),
        ("open", 2),
        ("open", None),
        ("named", 2),
        ("unknown", None),
        ("open", None),
        ("open", 1),
        ("named", None),
        ("unknown", None),
    ]
    receipts, web, previews = [], {}, {}
    for i, (kind, rank) in enumerate(starts):
        order = i % len(orders)
        asked = kind != "unknown"
        question = {"open": "Choose?", "named": "Which of Acme and Bravo?", "unknown": None}[kind]
        ending = {
            "kind": kind,
            "question": question,
            "conditions": [
                {
                    "subject": "company",
                    "name": "Acme",
                    "status": "mentioned",
                    "turns": [2] if kind == "named" else [],
                    "met": kind == "named" if asked else None,
                },
                {
                    "subject": "alternatives",
                    "min": 1,
                    "status": "mentioned",
                    "observed": ["Bravo"],
                    "met": True,
                },
            ],
        }
        turns = []
        for turn in range(1, 5 if asked else 4):
            key = f"answer-{i}-{turn}"
            final = turn == 4
            known = not ((turn == 1 and i in (0, 3)) or (turn == 3 and i == 11))
            turns.append(
                {
                    "turn": turn,
                    "node": f"{order}/{turn}",
                    "answered": True,
                    "extracted": known,
                    "rank": rank if final else None,
                    "run_key": key,
                    "answer_blob": f"blob-{key}",
                    "mention": ((final and rank is not None) or (turn == 2 and kind == "named"))
                    if known
                    else None,
                }
            )
            web[key] = {"signals": {"source": i % 2 == 0}}
        receipts.append(
            {
                "start": i,
                "order": order,
                "routing": [],
                "turns": turns,
                "ending": ending,
                "outcome_turn": 4 if asked else None,
                "outcome": "recommended" if rank else "not_recommended" if asked else "unknown",
            }
        )
        previews[str(i)] = {
            "mentioned": ending,
            "recommended": {
                **ending,
                "kind": "open" if asked else "unknown",
                "question": "Choose?" if asked else None,
            },
        }
    report.update(
        receipts=[*receipts, dict(receipts[0], start=len(receipts))],
        complete_starts=len(receipts),
        buyer_first_named_turn_by_order=[None] * len(orders),
        web_evidence=web,
        recovery={"receipts": []},
        closing_previews={
            "conditions": {
                v: {**policy["conditions"], "company": v} for v in ("mentioned", "recommended")
            },
            "yaml": {v: f"company: {v}" for v in ("mentioned", "recommended")},
            "dialogues": previews,
        },
    )
    source.write_text(json.dumps(report))
    html = out / "orders" / "funnel.html"
    write_order_report(html.parent, from_order_report(report, source))
    return html


def test_unsupported_archived_html_is_rejected(capsys):
    assert main(["report", "overview", str(ARCHIVED_PROTOTYPE)]) == 2
    assert "report folder or a saved report JSON" in capsys.readouterr().err


@pytest.mark.parametrize("published", [False, True])
def test_unsupported_conditional_policy_is_rejected(tmp_path, capsys, published):
    source = tmp_path / "orders_report.json"
    report = native_report()
    data = from_order_report(report, source) if published else report
    data["design"]["mentioned_comparisons"] = {
        "buyer": {"method": "mentioned-competitors-v1", "company": "Acme"}
    }
    source.write_text(json.dumps(data))
    assert main(["report", "overview", str(source)]) == 2
    assert "unsupported conditional closing" in capsys.readouterr().err


def test_module_positions_and_earlier_event_filters(query, order_funnel):
    aligned = query(
        "compare", order_funnel, "--module", LOOKUP, "--metric", "source", "--dialogue-ids"
    )
    assert aligned["status"] == "exploratory"
    assert [(t["a"]["turn"], t["b"]["turn"]) for t in aligned["turns"]] == [(1, 2), (1, 3), (2, 3)]
    assert all(t["a"]["assigned"] == t["b"]["assigned"] == 4 for t in aligned["turns"])
    assert [(t["a"]["hits"], t["b"]["hits"]) for t in aligned["turns"]] == [(2, 4), (2, 0), (4, 0)]
    reverse = query(
        "compare",
        order_funnel,
        "--module",
        LOOKUP,
        "--a",
        COPY + "," + LOOKUP,
        "--b",
        LOOKUP,
        "--metric",
        "source",
    )["turns"][0]
    assert reverse["a"]["turn"] == 2
    assert reverse["b"]["turn"] == 1
    assert reverse["difference_pp"]["observed"] == [50, 50]
    assert "primary" not in reverse
    for truth in ("yes", "true"):
        result = query(
            "replies",
            order_funnel,
            "--where",
            f"turn=1,source={truth}",
            "--where",
            "turn=2,mentioned=true",
            "--turn",
            "final",
            "--metric",
            "recommended",
            "--outcome",
            "yes",
            "--limit",
            "1",
            "--offset",
            "1",
        )
        assert result["summary"]["total"] == 3
        assert result["summary"]["hits"] == result["total"] == 2
        assert result["summary"]["misses"] == 1
        assert [r["dialogue_id"] for r in result["items"]] == [6]
    for negative in ("no", "false"):
        result = query("replies", order_funnel, "--where", f"question={LOOKUP},source={negative}")
        assert result["total"] == 6
        assert result["summary"]["unknown"] == 2
    assert query("replies", order_funnel, "--where", "turn=1,mentioned=unknown")["total"] == 2
    assert query("replies", order_funnel, "--where", "turn=final,recommended=unknown")["total"] == 2


@pytest.mark.parametrize(
    "expr",
    [
        "source=true",
        "turn=1,source=often",
        "turn=1,turn=2",
        "turn=2,unknown-key=yes",
        "turn=0",
        "turn=1,source==false",
        "turn=2,question=not_a_question",
        "turn=2,",
    ],
)
def test_invalid_cohort_returns_no_data(order_funnel, capsys, expr):
    assert main(["report", "replies", str(order_funnel), "--where", expr]) == 2
    streams = capsys.readouterr()
    assert "--where" in streams.err
    assert not streams.out


def test_columns_receipts_rule_and_redacted_answer(query, order_funnel):
    overview = query("overview", order_funnel)
    assert (overview["complete_starts"], overview["excluded_partial_starts"]) == (12, 1)
    assert overview["saved_closing"]["method"] == MENTIONED_METHOD
    result = query("compare", order_funnel, "--a", LOOKUP, "--turn", "final")["turns"][0]
    assert [result[s]["assigned"] for s in ("a", "b")] == [4, 8]
    assert [result[s]["hits"] for s in ("a", "b")] == [3, 3]
    assert [result[s]["unknown"] for s in ("a", "b")] == [1, 1]
    assert result["difference_pp"]["observed"] == pytest.approx([25, 62.5])
    for side, named, opened, unknown in (("a", 3, 0, 1), ("b", 2, 5, 1)):
        choices = {c["question"]: c["count"] for c in result[side]["continuations"]["choices"]}
        assert choices == {"named": named, "open": opened, "unknown": unknown}
    side_b = result["b"]["path"]
    rows = query(
        "replies",
        order_funnel,
        "--path",
        side_b,
        "--question",
        "open",
        "--outcome",
        "yes",
        "--limit",
        "1",
    )
    assert (rows["total"], rows["next_offset"]) == (2, 1)
    receipt = rows["items"][0]
    assert receipt["first_mention"] is True
    assert receipt["company_named_by_buyer"] is False
    answer = query("answer", order_funnel, receipt["run_key"])
    assert answer["rank"] >= 1
    assert answer["text"] is None
    assert not answer["text_available"]
    assert answer["uses"][0]["source_turn"] == 4
    for rule, named, opened in (("mentioned", 5, 5), ("recommended", 0, 10)):
        preview = query("closing", order_funnel, "--preview", rule, "--dialogue", "0")
        assert preview["counts"] == {"named": named, "open": opened, "unknown": 2}
        item = preview["dialogues"]["items"][0]
        assert item["observed"] == "named"
        assert item["preview"]["kind"] == ("named" if rule == "mentioned" else "open")
        assert (item["asked_question"] == item["preview"]["question"]) == (rule == "mentioned")
        assert preview["preview_conditions"]["company"] == rule
        assert item["preview"]["conditions"]
        assert preview["preview_yaml"]


def test_pooled_prefix_overlap_and_followup(query, order_funnel):
    a = f"{LOOKUP},{COPY}"
    b = f"{LOOKUP},{DELIVERY}"
    first = query("compare", order_funnel, "--a", a, "--b", b, "--turn", "1")["turns"][0]
    assert first["shared"]["assigned"] == 4
    assert first["shared"]["path"] == LOOKUP
    assert first["difference_pp"] is None
    assert {x["question"] for x in first["shared"]["continuations"]["choices"]} >= {COPY, DELIVERY}
    separate = query("compare", order_funnel, "--a", LOOKUP, "--b", COPY, "--turn", "1")["turns"][0]
    left, right = [
        {v["question"]: v["count"] for v in separate[s]["continuations"]["choices"]}
        for s in ("a", "b")
    ]
    assert left.keys() == right.keys()
    assert (left[COPY], right[COPY]) == (2, 0)
    plan = query(
        "plan-more", order_funnel, "--a", a, "--b", b, "--turn", "1", "--half-width-pp", "8"
    )
    assert (plan["target"], plan["half_width_pp"], plan["requires_new_budget"]) == (
        "shared rate",
        8,
        True,
    )
    for level in ("90", "95"):

        def diff(right, level=level):
            return query(
                "compare",
                order_funnel,
                "--a",
                a,
                "--b",
                right,
                "--turn",
                "final",
                "--confidence",
                level,
            )["turns"][0]["difference_pp"]

        disjoint, parent = diff(b), diff(LOOKUP)
        # The parent is a 50:50 mixture of the two children. Its shared weights cancel.
        for name in ("observed", "interval"):
            assert parent[name] == pytest.approx([x / 2 for x in disjoint[name]])
    same = query("compare", order_funnel, "--a", a, "--b", a, "--turn", "final")["turns"][0]
    assert same["difference_pp"] is None
    assert same["shared"]["assigned"] == 2
    assert "shared" in same["final_decision"]["hits_at"]["hits@1"]
    assert same["final_decision"]["hits_at"]["hits@1"]["difference_pp"] is None
    assert same["final_decision"]["hits_at"]["hits@3"]["difference_pp"] is None


def test_final_decision_closing_routes_and_top_k(query, order_funnel):
    def compare(a=LOOKUP, b="@other", metric="recommended", level="90"):
        return query(
            "compare",
            order_funnel,
            "--a",
            a,
            "--b",
            b,
            "--turn",
            "final",
            "--metric",
            metric,
            "--confidence",
            level,
        )["turns"][0]["final_decision"]

    detail = compare()
    assert detail == compare(metric="mentioned")
    assert detail["confidence"] == 90
    assert [row["kind"] for row in detail["closings"]] == ["named", "open", "unknown"]
    shares = [*detail["closings"], detail["hits_at"]["hits@1"]]
    wider = compare(level="95")
    reverse = compare(a="@other", b=LOOKUP)
    for observed, at95, swapped, (a, b) in zip(
        shares,
        [*wider["closings"], wider["hits_at"]["hits@1"]],
        [*reverse["closings"], reverse["hits_at"]["hits@1"]],
        [(3, 2), (0, 5), (1, 1), (1, 1)],
        strict=True,
    ):
        assert (observed["a"]["count"], observed["a"]["assigned"]) == (a, 4)
        assert (observed["b"]["count"], observed["b"]["assigned"]) == (b, 8)
        d = observed["difference_pp"]
        assert d["estimate"] == pytest.approx(100 * (a / 4 - b / 8))
        assert swapped["difference_pp"]["interval"] == pytest.approx(
            [-v for v in d["interval"][::-1]]
        )
        assert at95["difference_pp"]["interval"][0] < d["interval"][0]
        assert at95["difference_pp"]["interval"][1] > d["interval"][1]
    assert [detail["hits_at"]["hits@1"][s]["unknown"] for s in ("a", "b")] == [1, 1]
    top3 = detail["hits_at"]["hits@3"]
    assert top3["a"]["rate_pct"] == [75, 100]
    assert top3["b"]["rate_pct"] == [37.5, 50]
    assert top3["difference_pp"]["observed"] == pytest.approx([25, 62.5])
    assert top3["a"]["interval_pct"][0] < 75
    for path, expected in ((LOOKUP, 1), ("@other:" + LOOKUP, 1)):
        ranked = query("replies", order_funnel, "--path", path, "--rank", "1")
        assert ranked["total"] == expected
        assert all(r["recommended"] and r["rank"] == 1 for r in ranked["items"])


def test_pattern_sort_pagination_and_source_starts(query, order_funnel):
    rows = query("patterns", order_funnel, "--sort", "ascending", "--dialogue-ids")
    assert rows["total"] == 15
    gaps = [p["signed_gap_pp"] for p in rows["items"]]
    assert gaps == sorted(gaps)
    pattern = rows["items"][1]
    compared = query(
        "compare",
        order_funnel,
        "--a",
        pattern["select_a"],
        "--b",
        pattern["select_b"],
        "--turn",
        "final",
    )
    assert compared["turns"][0]["difference_pp"] == pattern["difference_pp"]
    assert len(pattern["b"]["dialogue_ids"]) == pattern["b"]["assigned"]
    desc = query("patterns", order_funnel, "--sort", "descending", "--offset", "1", "--limit", "2")
    assert [p["signed_gap_pp"] for p in desc["items"]] == sorted(gaps, reverse=True)[1:3]
    neg = query("patterns", order_funnel, "--sort", "negative")
    assert neg["items"]
    assert all(p["difference_pp"]["observed"][1] < 0 for p in neg["items"])


@pytest.mark.parametrize(
    ("turn", "pairs", "unknown"), [("1", 3, 2), ("2", 15, 0), ("3", 15, 1), ("final", 15, 2)]
)
def test_screens_each_distinct_observed_prefix_once_including_zero_hits(
    query, order_funnel, turn, pairs, unknown
):
    result = query("patterns", order_funnel, "--turn", turn)
    assert result["scope"] == "pairs"
    assert result["turn_sample"]["assigned"] == 12
    assert result["turn_sample"]["unknown"] == unknown
    assert result["turn_sample"]["hits"] == (6 if turn == "final" else 0)
    distinct_pairs = {frozenset((p["select_a"], p["select_b"])) for p in result["items"]}
    assert len(distinct_pairs) == pairs == result["total"]
    for item in result["items"]:
        assert len(item["path_a"]) == (3 if turn == "final" else int(turn))
        assert item["select_a"] != item["select_b"]
        if turn == "2":
            assert item["difference_pp"]["observed"] == [0, 0]
            assert item["difference_pp"]["interval"][0] < 0 < item["difference_pp"]["interval"][1]
    if turn == "final":
        assert query("patterns", order_funnel, "--scope", "branches")["total"] == 6


def native_report():
    orders = [["a", "b"], ["b", "a"]]
    design = {
        "method": "balanced-independent-orders-v1",
        "buyer_mode": "adaptive",
        "order_catalog": ALL_PERMUTATIONS,
        "recommendation_endpoint": "last_substantive",
        "provider": "openai",
        "harness": "bb",
        "mention_method": "contextual",
        "ending": None,
        "orders": orders,
        "endpoints": ["one", "two"],
        "layout": "1,1",
        "company": "Acme",
        "brief": "buyer",
        "confidence": 92.5,
        "buyer_brief": "Original brief",
        "reviewed_dialogues": {
            "one": ["Opening A", "Ask B", "Choose?"],
            "two": ["Opening B", "Ask A", "Choose?"],
        },
    }
    turn = {
        "turn": 2,
        "answered": True,
        "mention": True,
        "extracted": True,
        "rank": 2,
        "answer_blob": "reply-hash",
        "run_key": "rk",
        "mention_evidence": {"quote": "Acme", "role": "purchase_option"},
    }
    first = {
        "start": 0,
        "routing": [],
        "order": 0,
        "outcome": "recommended",
        "outcome_turn": 2,
        "turns": [turn],
    }
    return {
        "design": design,
        "complete_starts": 2,
        "receipts": [
            first,
            {
                "start": 1,
                "routing": [],
                "order": 1,
                "outcome": "unknown",
                "outcome_turn": None,
                "turns": [],
            },
            dict(first, start=2),
        ],
        "routing_questions": {},
        "buyer_first_named_turn_by_order": [None, None],
        "recovery": {"receipts": [{"start": 1, "routing": []}]},
        "web_evidence": {"rk": {"signals": {"searched": True}}},
    }


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("decision", {"open": 2}),
        ("fixed", {"named": 2}),
        ("mentioned", {"named": 2, "open": 0}),
        ("stop", {"named": 2}),
    ],
)
def test_enumerated_closings_follow_the_saved_plan(tmp_path, query, selection, expected):
    import shutil
    import subprocess

    source = tmp_path / "orders_report.json"
    report = native_report()
    design = report["design"]
    if selection == "fixed":
        design["ending"] = "Bravo"
    elif selection == "decision":
        report["question_labels"] = dict.fromkeys(design["endpoints"], "Choose a pilot")
    else:
        policy = MentionedComparison("Acme", "Which of {options}?", 2, (), ()).snapshot()
        policy["fallback"] = "stop" if selection == "stop" else "decision"
        design["mentioned_comparisons"] = {"buyer": policy}
    first = report["receipts"][0]
    first["outcome_turn"] = first["turns"][0]["turn"] = 3
    if selection in ("mentioned", "stop"):
        first["ending"] = {"kind": "named", "question": "Acme or Bravo?"}
    report["receipts"] = [first, dict(first, start=1, order=1)]
    write_order_report(tmp_path, from_order_report(report, source))
    assert query("closing", tmp_path)["counts"] == expected
    rows = query("compare", tmp_path, "--a", "a", "--b", "b")["turns"]
    for col in ("a", "b"):
        choices = rows[-2][col]["continuations"]["choices"]
        assert {r["question"] for r in choices} == set(expected)
    assert [r["kind"] for r in rows[-1]["final_decision"]["closings"]] == list(expected)
    if node := shutil.which("node"):
        runner = REPO_ROOT / "tests/calibration/scenario_funnel_browser.cjs"
        view = json.loads(
            subprocess.check_output([node, runner, tmp_path / "funnel.html", "enumeration"])
        )
        for mode in ("single", "compare"):
            labels = dict(view[mode]["details"])
            assert set(labels) - {"closing-heading"} == set(expected)
            if selection == "decision":
                assert labels["open"] == "Choose a pilot"
                assert labels["open"] in view[mode]["outline"]
            if selection == "fixed":
                assert labels["named"] == "Acme vs Bravo"


def test_enumerated_mention_origin_uses_the_actual_source_reply(tmp_path, query):
    report = native_report()
    report["design"]["mentioned_comparisons"] = {
        "buyer": MentionedComparison("Acme", "Which of {options}?", 2, (), ()).snapshot()
    }
    report["design"]["reviewed_dialogues"]["two"][0] = "We use Acme. What about B?"
    report["buyer_first_named_turn_by_order"] = [None, 1]
    starts = [
        # order, observed mention labels, effective final, recorded closing, final outcome
        (0, [False, False, True], 3, "named", "not_recommended"),
        (0, [False, True, True], 3, "open", "not_recommended"),
        (1, [False, True, True], 3, "open", "not_recommended"),
        (0, [None, True, True], 3, "open", "not_recommended"),
        (0, [False, True], 2, "named", "not_recommended"),
        (0, [True], None, "unknown", "unknown"),
        (0, [], None, "unknown", "pruned"),
        (0, [False, False, True], 3, "unknown", "not_recommended"),
    ]
    receipts = []
    for i, (order, mentions, source_turn, closing, outcome) in enumerate(starts):
        turns = [
            {"turn": t, "run_key": f"{i}-{t}", "answered": True, "mention": m, "extracted": True}
            for t, m in enumerate(mentions, 1)
        ]
        receipts.append(
            {
                "start": i,
                "routing": [],
                "order": order,
                "turns": turns,
                "ending": {"kind": closing},
                "outcome_turn": source_turn,
                "outcome": outcome,
            }
        )
    report.update(complete_starts=len(starts), receipts=receipts, recovery={"receipts": []})
    source = tmp_path / "orders_report.json"
    source.write_text(json.dumps(report))

    def origins(turn):
        rows = query("replies", source, "--turn", turn)["items"]
        return [(r["first_mention"], r["company_named_by_buyer"]) for r in rows]

    assert origins("2")[:5] == [
        (False, False),
        (True, False),
        (True, True),
        (None, False),
        (True, False),
    ]
    assert origins("final") == [
        (True, True),
        (False, False),
        (False, True),
        (False, False),
        (True, False),
        (None, None),
        (None, None),
        (True, None),
    ]
    uses = query("answer", source, "4-2")["uses"]
    assert [(r["source_turn"], r["first_mention"], r["company_named_by_buyer"]) for r in uses] == [
        (2, True, False),
        (2, True, False),
    ]


@pytest.mark.parametrize(
    "missing", ["buyer_first_named_turn_by_order", "confidence", "order_catalog", "outcome_turn"]
)
def test_incomplete_order_protocol_is_rejected(tmp_path, capsys, missing):
    report = native_report()
    if missing == "outcome_turn":
        del report["receipts"][0][missing]
    elif missing in report["design"]:
        del report["design"][missing]
    else:
        del report[missing]
    source = tmp_path / "orders_report.json"
    source.write_text(json.dumps(report))
    assert main(["report", "overview", str(source)]) == 2
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    ("provider", "box", "hidden"),
    [
        ("openai", "bb", {"returned"}),
        ("google", "bb", {"source"}),
        ("anthropic", "bb", set()),
        ("openai", "wb", set()),
        ("google", "wb", set()),
        ("anthropic", "wb", set()),
    ],
)
def test_web_picker_uses_the_adapter_even_when_evidence_is_missing(
    tmp_path, query, provider, box, hidden
):
    report = native_report()
    report["design"].update(provider=provider, harness=box)
    source = tmp_path / "order_report.json"
    source.write_text(json.dumps(report))
    metrics = query("overview", source)["web_metrics"]
    expected = {"searched", "query", "source", "requested", "returned", "linked"} - hidden
    if box == "bb" and provider in {"openai", "anthropic"}:
        expected.update({"external_mention", "external_link"})
    assert set(metrics) == expected
    if box == "wb":
        assert metrics["returned"] == "Readable company page returned"
    for key in hidden:
        assert main(["report", "compare", str(source), "--a", "a", "--metric", key]) == 2
    # The final outcome draws on the second reply; an unobserved dialogue remains unknown.
    sample = query(
        "compare", source, "--a", "*", "--b", "*", "--turn", "final", "--metric", "searched"
    )["turns"][0]["shared"]
    assert (sample["hits"], sample["known"], sample["unknown"]) == (1, 1, 1)
    assert sample["rate_pct"] == [50, 100]
    empty = query("compare", source, "--a", "a", "--turn", "final", "--metric", "query")["turns"][0]
    assert empty["a"]["rate_pct"] is None
    assert empty["difference_pp"] is None
    assert query("patterns", source, "--metric", "query")["total"] == 0
    unknowns = query("replies", source, "--metric", "searched", "--outcome", "unknown")
    assert [r["dialogue_id"] for r in unknowns["items"]] == [1]


def test_checkpoint_report_and_sibling_only_for_native_source(tmp_path, query):
    source = tmp_path / "order_report.json"
    source.write_text(json.dumps(native_report()))
    graph = {
        **from_order_report(native_report(), source),
        "texts": {"reply-hash": "We recommend Acme."},
    }
    (tmp_path / "order").mkdir()
    (tmp_path / "order" / "report.json").write_text(json.dumps(graph))
    overview = query("overview", source)
    assert overview["model"] is None
    assert overview["complete_starts"] == 2
    assert overview["excluded_partial_starts"] == 1
    assert overview["excluded_recovery_receipts"] == 1
    assert overview["default_confidence"] == 92.5
    compared = query("compare", source, "--a", "a", "--turn", "final")
    row = compared["turns"][0]
    assert compared["confidence"] == 92.5
    assert row["a"]["rate_pct"] == [100, 100]
    assert (row["a"]["assigned"], row["a"]["answered"], row["a"]["from_previous_reply"]) == (
        1,
        0,
        1,
    )
    assert row["b"]["rate_pct"] == [0, 100]
    detail = row["final_decision"]
    assert {r["kind"]: r["a"]["count"] for r in detail["closings"]}["skipped"] == 1
    assert detail["hits_at"]["hits@3"]["a"]["rate_pct"] == [100, 100]
    assert detail["hits_at"]["hits@3"]["b"]["rate_pct"] == [0, 100]
    assert detail["hits_at"]["hits@1"]["b"]["unknown"] == 1
    receipt = query("replies", source, "--question", "skipped")["items"][0]
    assert (receipt["source_turn"], receipt["turn"], receipt["buyer_question"]) == (2, 3, "Ask B")
    assert receipt["answered_at_turn"] is False
    actual = query("replies", source, "--turn", "2", "--dialogue", "0")["items"][0]
    assert actual["answered_at_turn"] is True
    assert actual["run_key"] == receipt["run_key"]
    assert query("answer", source, "rk")["text"] == "We recommend Acme."
    assert query("closing", source)["counts"]["skipped"] == 1
    report = native_report()
    report["model"] = "openai/study-model"
    report["complete_starts"] = 0
    source.write_text(json.dumps(report))
    assert query("overview", source)["model"] == "openai/study-model"
    empty = query("compare", source, "--a", "a", "--turn", "final")["turns"][0]
    assert empty["a"]["assigned"] == 0
    assert empty["a"]["interval_pct"] == [0, 100]
    assert empty["a"]["continuations"]["choices"][0]["share_pct"] is None
    assert empty["final_decision"]["hits_at"]["hits@1"]["difference_pp"] is None
    assert empty["final_decision"]["hits_at"]["hits@1"]["a"]["share_pct"] is None
    assert empty["final_decision"]["hits_at"]["hits@3"]["a"]["interval_pct"] is None


def test_recorded_routing_preserves_incomplete_blocks_and_distinct_recovery_decisions(
    tmp_path, query, capsys
):
    source, html = tmp_path / "order_report.json", tmp_path / "export"
    report = native_report()
    original, _, partial = report["receipts"]
    question = "one/final/3"
    decision = {
        "run_key": "selector",
        "parent_reply": "rk",
        "status": "evaluated",
        "suitable": {question: False},
        "reasons": {question: "The buyer already has a choice."},
    }
    original["routing"] = [decision]
    recovery = dict(original, routing=[decision, dict(decision, run_key="retried-selector")])
    report["recovery"]["receipts"] = [recovery]
    report["routing_questions"] = {question: "Choose?"}
    partial["routing"] = [dict(decision, parent_reply="partial-answer")]
    partial["turns"] = [dict(partial["turns"][0], run_key="partial-answer", answer_blob="partial")]
    source.write_text(json.dumps(report))
    (tmp_path / "order").mkdir()
    (tmp_path / "order" / "report.json").write_text(
        json.dumps(
            {**from_order_report(report, source), "texts": {"partial": "The original answer."}}
        )
    )
    assert main(["report", "funnel", str(source), "--out", str(html)]) == 0
    capsys.readouterr()
    for saved in (source, html):
        overview = query("overview", saved)
        assert overview["complete_starts"] == 2
        assert overview["routing"]["additional_decisions"] == 2
        rows = query("transitions", saved, question, "--turn", "2")["items"]
        assert [r["sample"] for r in rows] == ["complete", "partial", "recovery"]
        assert all(r["questions"][question] == "Choose?" for r in rows)
        answer = query("answer", saved, "partial-answer")
        assert answer["text"] == "The original answer."
        assert answer["uses"][0]["sample"] == "partial"


def test_final_counts_one_result_per_dialogue_when_an_earlier_reply_resolves_the_choice(
    tmp_path, query, capsys
):
    source = tmp_path / "order_report.json"
    report = native_report()
    report["design"].update(
        layout="1,1,1",
        orders=[["a", "b", "c"], ["b", "a", "c"]],
        reviewed_dialogues={
            "one": ["Ask A", "Ask B", "Ask C", "Choose?"],
            "two": ["Ask B", "Ask A", "Ask C", "Choose?"],
        },
    )
    routes = [
        (3, False, None),  # A competitor won. Seller absent.
        (3, True, 2),  # The seller was second.
        (3, True, None),  # Mentioned only.
        (4, True, 1),  # Separate closing reply.
    ]
    receipts = []
    for i, (turn, mention, rank) in enumerate(routes):
        answer = {
            "turn": turn,
            "answered": True,
            "extracted": True,
            "mention": mention,
            "rank": rank,
            "run_key": f"reply-{i}",
            "answer_blob": f"blob-{i}",
        }
        receipts.append(
            {
                "start": i,
                "routing": [],
                "order": i % 2,
                "outcome": "recommended" if rank else "not_recommended",
                "outcome_turn": turn,
                "turns": [answer],
            }
        )
    receipts.extend(
        [
            {
                "start": 4,
                "order": 0,
                "routing": [],
                "outcome_turn": None,
                "outcome": "pruned",
                "turns": [],
            },
            {
                "start": 5,
                "order": 1,
                "routing": [],
                "outcome_turn": None,
                "outcome": "unknown",
                "turns": [],
            },
        ]
    )
    report.update(complete_starts=len(receipts), receipts=receipts, recovery={"receipts": []})
    source.write_text(json.dumps(report))
    args = ["compare", source, "--a", "*", "--b", "*", "--turn", "final"]
    rec = query(*args)["turns"][0]
    cell = rec["shared"]
    assert (cell["assigned"], cell["answered"], cell["from_previous_reply"]) == (6, 1, 3)
    assert (cell["hits"], cell["known"], cell["unknown"]) == (2, 5, 1)
    assert query(*args, "--metric", "mentioned")["turns"][0]["shared"]["hits"] == 3
    assert rec["final_decision"]["hits_at"]["hits@3"]["shared"]["count"] == 2
    rule = query("closing", source)
    assert rule["counts"] == {"open": 1, "skipped": 4, "unknown": 1}
    receipt = query("replies", source, "--turn", "final", "--dialogue", "0")["items"][0]
    assert (receipt["source_turn"], receipt["answered_at_turn"], receipt["rank"]) == (
        3,
        False,
        None,
    )
    assert receipt["recommended"] is False
    assert rule["dialogues"]["items"][0]["asked_question"] is None
    early = query("answer", source, "--dialogue", "1", "--turn", "final")
    assert early["order"] == ["b", "a", "c"]
    assert early["turn"] == 3
    assert early["final"]
    assert early["question"] == "Ask C"
    assert early["rank"] == 2
    assert early["hits@1"] is False
    assert early["hits@3"] is True
    assert early["text"] is None
    assert not early["text_available"]
    assert early["run_key"] == query("answer", source, "--dialogue", "1", "--turn", "3")["run_key"]
    assert main(["report", "answer", str(source), "--dialogue", "1", "--turn", "4"]) == 2
    assert "no saved reply" in capsys.readouterr().err


def test_final_details_weight_assigned_starts_and_keep_missing_ranks(tmp_path, query):
    report = native_report()
    first, second, _ = report["receipts"]
    source_turn = first["turns"][0]
    report["complete_starts"] = 4
    report["receipts"] = [
        dict(first, turns=[dict(source_turn, rank=1, run_key="a1")]),
        dict(first, start=1, order=1, turns=[dict(source_turn, rank=3, run_key="b3")]),
        dict(second, start=2, outcome="pruned"),
        dict(first, start=3, order=1, turns=[dict(source_turn, rank=None, run_key="b_missing")]),
    ]
    source = tmp_path / "checkpoint.json"
    source.write_text(json.dumps(report))
    separate, overlapping = [
        query("compare", source, "--a", "a", "--b", b, "--turn", "final")["turns"][0][
            "final_decision"
        ]
        for b in ("b", "*")
    ]
    first = separate["hits_at"]["hits@1"]["b"]
    assert (first["count"], first["assigned"], first["unknown"]) == (0, 3, 1)
    assert first["rate_pct"] == pytest.approx([0, 100 / 3])
    third = separate["hits_at"]["hits@3"]["b"]
    assert third["rate_pct"] == pytest.approx([100 / 3, 200 / 3])
    assert overlapping["hits_at"]["hits@1"]["difference_pp"]["estimate"] == 75
    assert overlapping["hits_at"]["hits@1"]["difference_pp"]["interval"] == pytest.approx(
        [0.75 * x for x in separate["hits_at"]["hits@1"]["difference_pp"]["interval"]]
    )


def test_question_graph_exact_evidence_and_scoped_nodes(tmp_path, query):
    reply = {
        "run_key": "key",
        "answer_blob": "a" * 64,
        "repeat": 0,
        "mentioned": None,
        "extracted": True,
        "rank": None,
        "ending": {"kind": "named", "question": "Compare Acme with B?"},
    }
    node = {
        "id": "q",
        "prompt": "Compare {options}?",
        "parent": None,
        "answered": 1,
        "answers": [reply],
        "transitions": [{"parent_run": "original", "admission": "admitted", "reason": "Relevant"}],
        "company_named": True,
        "mentions": 0,
        "recommendations": 0,
        "valid": 1,
    }
    trace = {"actions": [{"action": "open"}], "errors": [], "signals": {"source": None}}
    graph = graph_snapshot(
        "agreement",
        "Acme",
        [
            {"arm": "bb", "box": "bb", "provider": "openai", "partial": False, "nodes": [node]},
            {
                "arm": "wb",
                "box": "wb",
                "provider": "openai",
                "partial": False,
                "nodes": [dict(node, answers=[], answered=0, valid=0)],
            },
        ],
        {"key": trace},
        [
            {"provider": "openai", "arm": arm, "counts": {"requested": 1, "returned": 0}}
            for arm in ("bb", "wb")
        ],
        90,
        lambda sha: "Actual answer",
        mention_method="contextual",
    )
    source = tmp_path / "funnel.html"
    source.write_text('<script>throw "do not execute"</script>')
    (tmp_path / "report.json").write_text(json.dumps(graph))
    overview = query("overview", source)
    groups = overview["groups"]
    assert [row["counts"] for row in overview["summary"]] == [
        {"requested": 1},
        {"requested": 1, "returned": 0},
    ]
    assert len(groups) == 2
    assert "returned" not in groups[0]["web_metrics"]
    assert "returned" in groups[1]["web_metrics"]
    assert (
        query(
            "replies",
            source,
            "--group",
            "0",
            "--node",
            "q",
            "--metric",
            "source",
            "--outcome",
            "unknown",
        )["total"]
        == 1
    )
    assert query("paths", source, "--group", "1", "--visited")["total"] == 0
    assert query("paths", source, "--group", "0", "--node", "q")["items"][0][
        "visibility_counts"
    ] == json.loads(json.dumps(node["visibility_counts"]))
    selected = query(
        "replies",
        source,
        "--group",
        "0",
        "--node",
        "q",
        "--metric",
        "mentioned",
        "--outcome",
        "unknown",
    )["items"][0]
    assert selected["buyer_question"] == "Compare Acme with B?"
    answer = query("answer", source, selected["run_key"])
    assert answer["text"] == "Actual answer"
    assert answer["web_evidence"] == trace
    assert query("transitions", source, "q", "--group", "0")["items"][0]["reason"] == "Relevant"


@pytest.mark.parametrize(
    ("command", "args"),
    [
        ("compare", ["--a", "no_such_requirement"]),
        ("compare", ["--a", LOOKUP, "--turn", "0"]),
        ("patterns", ["--confidence", "93"]),
        ("answer", ["unknown-key"]),
        ("plan-more", ["--a", LOOKUP, "--half-width-pp", "0"]),
        ("replies", ["--group", "0"]),
    ],
)
def test_invalid_selection_returns_no_data(capsys, order_funnel, command, args):
    assert main(["report", command, str(order_funnel), *args]) == 2
    streams = capsys.readouterr()
    assert streams.err
    assert not streams.out


def test_browser_and_reader_agree_on_partial_ranks(order_funnel):
    import shutil
    import subprocess

    from brao.calibration.rank_metrics import answer_hit

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is used only to check the standalone browser calculation")
    replies = [
        {"recommended": True, "rank": 1, "competitor_issue": "missing"},
        {"recommended": True, "rank": None, "rank_bounds": [2, 3]},
        {"recommended": True, "rank": None, "rank_bounds": [1, 2]},
        {"recommended": True, "rank": None, "rank_issue": "duplicate_product_rank"},
        {"recommended": False},
        {"recommended": None},
    ]
    html = order_funnel.read_text()
    script = (
        "function productHit("
        + html.split("function productHit(", 1)[1].split("function productNotes(", 1)[0]
    )
    script += """
    const cases = JSON.parse(process.argv[1]);
    console.log(JSON.stringify(cases.map(row => [1,2,3].map(k => productHit(row.recommended, row, k)))));
    """
    actual = json.loads(
        subprocess.check_output([node, "-e", script, json.dumps(replies)], text=True)
    )
    assert actual == [[answer_hit(row, k) for k in (1, 2, 3)] for row in replies]


def test_browser_and_reader_contrasts_agree_across_paths_and_levels(order_funnel):
    """The standalone browser and the local Python reader share the saved confidence bounds."""
    import shutil
    import subprocess

    from brao.calibration.funnel_reader import read_funnel

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is used only to check the standalone browser calculation")
    source = order_funnel
    runner = REPO_ROOT / "tests/calibration/scenario_funnel_browser.cjs"
    view = json.loads(subprocess.check_output([node, runner, source, "enumeration"], text=True))
    assert view["meta"].startswith("Enumerate")
    assert "adaptive buyer" in view["meta"]
    assert "openai/example-answer-model" in view["meta"]
    js = """
    const fs = require('node:fs'), vm = require('node:vm');
    const html = fs.readFileSync(process.argv[1], 'utf8');
    const data = JSON.parse(fs.readFileSync(require('node:path').join(require('node:path').dirname(process.argv[1]), 'report.json')));
    const inline = html.split('function renderReport(data) {')[1];
    const script = inline.split('function rowsFor(')[0] +
      'function magnitude(' + inline.split('function magnitude(')[1].split('function renderPatterns(')[0];
    const context = {data, document:{getElementById:()=>({})}, Intl, URLSearchParams, location:{hash:""}};
    const checks = vm.runInNewContext(script + `
      const checks=[];
      const paths=[...new Set(data.orders.flatMap(o=>o.map((_,i)=>o.slice(0,i+1).join(","))))];
      for (const a of paths) for(const b of [...paths,"rest"]) {
        const right=b==="rest" && typeof REST==="string"?[REST]:b.split(",");
        const selected=[indices(a.split(","),right),indices(right,a.split(","))];
        for (const level of data.levels) for(const m of ["r","m","source","hits@3"]) for(let t=0;t<=LAST;t++){
          state.level=level;
          const s=commonScope(selected,t);
          const x=s?summary(s.ids,t,m):difference(...selected,t,m);
          const final=t===LAST && m==="r" ? finalDecision(selected,level) : null;
          checks.push([a,b,t,m,level,!!s,[x.lo,x.hi,x.cil,x.ciu],final]);
        }
      }
      const screens=[];
      for (const scope of ['branches','pairs']) for (const level of data.levels)
        for(const m of ['r','m','source','hits@3']) for(let t=0;t<=LAST;t++){
          state.level=level;
          screens.push([scope,level,m,t,screen(t,m,'absolute',scope).map(p=>
            [p.left,p.right,p.aStats.h,p.bStats.h,p.d.lo,p.d.hi,p.d.cil,p.d.ciu])]);
        }
      const chosen=[data.orders[2],data.orders[4]];
      Object.assign(state,{metric:"m",level:95,scan:1,sort:"ascending",scope:"branches"});
      location.hash=fragmentFor(chosen,true);
      Object.assign(state,{metric:"r",level:90,scan:LAST,sort:"absolute",scope:"pairs"});
      const focus=readFragment();
      const link=[focus,state.paths,state.metric,state.level,state.scan,state.sort,state.scope];
      location.hash=fragmentFor(chosen);
      ({checks,screens,link,focusForPlainSelection:readFragment()});`,context);
    process.stdout.write(JSON.stringify(checks));
    """
    expected = json.loads(subprocess.check_output([node, "-e", js, str(source)], text=True))
    report = read_funnel(source)
    assert expected["link"] == [
        True,
        [report.orders[2], report.orders[4]],
        "m",
        95,
        1,
        "ascending",
        "branches",
    ]
    assert expected["focusForPlainSelection"] is False
    for a, b, t, metric, level, shared, bounds, browser_final in expected["checks"]:
        result = report.compare(
            a,
            "@other" if b == "rest" else b,
            [t],
            {"m": "mentioned", "r": "recommended", "source": "source", "hits@3": "hits@3"}[metric],
            level,
        )["turns"][0]
        if shared:
            assert result["difference_pp"] is None
            pair = result["shared"]
            assert [*pair["rate_pct"], *pair["interval_pct"]] == pytest.approx(bounds)
        else:
            diff = result["difference_pp"]
            assert [*diff["observed"], *diff["interval"]] == pytest.approx(bounds)
        if browser_final is not None:
            detail = result["final_decision"]
            assert browser_final["confidence"] == level
            assert [r["kind"] for r in detail["closings"]] == [
                r["kind"] for r in browser_final["closings"]
            ]
            for py, js_value in zip(
                detail["closings"],
                browser_final["closings"],
                strict=True,
            ):
                for s in ("shared",) if shared else ("a", "b"):
                    for field, value in py[s].items():
                        assert js_value[s][field] == pytest.approx(value)
                if shared:
                    assert js_value["difference_pp"] is None
                else:
                    assert js_value["difference_pp"]["estimate"] == pytest.approx(
                        py["difference_pp"]["estimate"]
                    )
                    assert js_value["difference_pp"]["interval"] == pytest.approx(
                        py["difference_pp"]["interval"]
                    )
    for scope, level, m, t, pairs in expected["screens"]:
        metric = {"m": "mentioned", "r": "recommended", "source": "source", "hits@3": "hits@3"}[m]
        actual = report.patterns(t, metric, level, "absolute", scope)
        checks = {(tuple(left), tuple(right)): values for left, right, *values in pairs}
        assert len(actual) == len(checks) == len(pairs)
        for item in actual:
            key = tuple(
                tuple(report.orders.index(o) for o in item[s]["orders"]) for s in ("a", "b")
            )
            diff = item["difference_pp"]
            assert checks[key] == pytest.approx(
                [item["a"]["hits"], item["b"]["hits"], *diff["observed"], *diff["interval"]]
            )


def test_grouped_turns_and_deeper_siblings_keep_the_reviewed_questions(tmp_path, query):
    source = tmp_path / "orders.json"
    report = native_report()
    design = report["design"]
    orders = [list(o) for o in permutations("abcd")]
    design.update(orders=orders, layout="1,1,2", endpoints=[str(i) for i in range(len(orders))])
    design["reviewed_dialogues"] = {
        str(i): [o[0], o[1], " + ".join(o[2:]), "Who would you choose?"]
        for i, o in enumerate(orders)
    }
    report["buyer_first_named_turn_by_order"] = [None] * len(orders)
    report["complete_starts"] = len(orders)
    report["receipts"] = [
        {
            "start": i,
            "order": i,
            "routing": [],
            "outcome_turn": None,
            "outcome": "pruned",
            "turns": [],
        }
        for i in range(len(orders))
    ]
    source.write_text(json.dumps(report))
    assert query("paths", source, "--path", "a,b")["children"] == ["a,b,c+d", "a,b,d+c"]
    patterns = query(
        "patterns", source, "--scope", "branches", "--turn", "final", "--limit", "100"
    )["items"]
    three_siblings = next(p for p in patterns if p["select_a"] == "a,b")
    assert three_siblings["select_b"] == "@siblings:a,b"
    assert three_siblings["b"]["assigned"] == 4
    leaf = next(p for p in patterns if p["select_a"] == "a,b,c+d")
    assert leaf["paths_b"] == [["a", "b", "d+c"]]
    assert leaf["a"]["rate_pct"] == [0, 0]
    assert query("patterns", source, "--turn", "2", "--limit", "1")["total"] == 66
    assert query("patterns", source, "--turn", "final", "--limit", "1")["total"] == 276
