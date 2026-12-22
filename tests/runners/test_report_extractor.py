"""Public extractor queries use only retained evidence, with no paid or HTTP calls."""

import json

import pytest

from brao.calibration.extractor_metrics import aggregate, score
from brao.calibration.extractor_report import attach_extractor
from brao.calibration.page_reads import claude_documents
from brao.errors import ConfigError
from brao.storage.blobs import BlobStore
from tests.runners.test_buyer_modes import buyer  # noqa: F401
from tests.runners.test_company import check_path, cli  # noqa: F401
from tests.runners.test_graybox import baseline_command, experiment  # noqa: F401
from tests.runners.test_graybox_actions import prepare, read
from tests.runners.test_page_hypothesis import PRICING, SUPPORT
from tests.runners.test_whitebox_measure import wb_study  # noqa: F401


def test_macro_read_means_have_individual_denominators():
    first = score("Ж Я Ж", "ж ж я")
    assert first["rouge_1"]["recall"] == 1
    assert first["rouge_2"]["precision"] == 0.5
    assert first["rouge_l"]["f1"] == pytest.approx(2 / 3)
    second = score("A", "A B C")
    assert second["rouge_2"]["recall"] is None
    stats = aggregate([{"delivered": first}, {"delivered": second}, {}], "delivered")
    assert stats["comparable"] == 2
    assert stats["rouge_1"]["f1"] == 0.75
    assert stats["numbers"]["recall"] is None
    assert stats["rouge_2"]["n"] == {"precision": 2, "recall": 1, "f1": 2}
    assert score("A\n B", "A B")["exact_match"]
    same = score(
        "$20.00 for 50,000 [page](https://a.com/red/123)", "$20 for 50000 https://a.com/red/123#x"
    )
    assert same["links"]["f1"] == same["numbers"]["f1"] == 1
    assert score("20", "30")["numbers"]["f1"] == 0


def test_claude_separate_navigation_from_extraction(tmp_path):
    blobs = BlobStore.local(tmp_path)
    raw = [
        {
            "content": [
                {
                    "type": "web_fetch_tool_result",
                    "content": {
                        "url": url,
                        "content": {"source": {"type": "text", "data": text}},
                    },
                }
                for url, text in [(PRICING, "A B C"), (PRICING, "X Y Z"), (SUPPORT, "D E F")]
            ]
        }
    ]
    native = claude_documents(raw, blobs.put(json.dumps(raw), "application/json").sha256)
    full = blobs.put("A B C", "text/plain").sha256
    short = blobs.put("A B", "text/plain").sha256
    step = {
        "boxes": {"blackbox": {"run_key": "native"}, "graybox": {"answer_blob": "saved"}},
        "sources": [
            {
                "box": "graybox",
                "url": PRICING,
                "status": "ok",
                "documents": {
                    "original": {
                        "delivered_blob": short,
                        "delivered_to": "python",
                        "extracted_blob": full,
                    }
                },
            }
        ],
    }
    report = {
        "graybox": {"design": {"provider": "anthropic", "comparison_kind": "agreement"}},
        "dialogues": [{"turns": [step]}],
        "web": {"native": {"native_documents": native}},
        "texts": {},
    }
    attach_extractor(report, blobs, {})
    assert "A B C" not in json.dumps(report)
    ok, missing, other = sorted(
        step["extractor"], key=lambda r: (r["url"] != PRICING, r["read_id"])
    )
    assert ok["delivered_to"] == "python"
    assert ok["extracted"]["exact_match"]
    assert ok["delivered"]["rouge_l"]["recall"] == pytest.approx(2 / 3)
    assert missing["reason"] == other["reason"] == "missing_graybox_read"


def test_extractor_join_by_result_and_no_credit_for_copy(experiment):  # noqa: F811
    args, source, _, requests, fetched = experiment
    prepare(source, [read(text="A B C"), read(text="B C A", pattern="B"), read(SUPPORT)])
    command, folder = baseline_command(args, source)
    control = source.parent / "page.txt"
    control.write_text("A B C")
    cli(*command, "--pairs", 1, "--original-page", f"{PRICING}={control}", "--approve-usd", 5)
    report = next(folder.glob("graybox-agreement-openai-*/report.json"))
    summary = json.loads(cli("report", "extractor", report.parent, "--by-scenario"))
    assert summary["pairs"] == 1
    assert summary["summary"]["observations"] == 3
    assert summary["summary"]["extracted"]["comparable"] == 2
    assert summary["summary"]["extracted"]["exact_match"] == 0.5
    assert summary["summary"]["delivered"]["unavailable"] == {"replayed_native": 1}
    selected = json.loads(
        cli(
            "report",
            "extractor",
            report,
            "--scenario",
            summary["scenarios"][0],
            "--turn",
            2,
            "--url",
            PRICING + "#section",
        )
    )
    assert selected["summary"]["observations"] == 2
    assert next(iter(summary["by_scenario"].values()))["summary"] == summary["summary"]
    assert not json.loads(cli("report", "extractor", report, "--turn", "final"))["urls"]
    with pytest.raises(ConfigError, match="Agreement"):
        cli("report", "extractor", source)
    for option, value in [("--turn", "0"), ("--url", "relative"), ("--scenario", "missing")]:
        with pytest.raises(ConfigError):
            cli("report", "extractor", report, option, value)
    assert not fetched
    assert len(requests) == 3


def test_unconfirmed_redirect_is_one_request_and_failed_retry_does_not_consume_text(tmp_path):
    from brao.calibration.extractor_report import _observations

    blobs = BlobStore.local(tmp_path)
    digest = blobs.put("Content", "text/plain").sha256
    other = read()
    other["results"][0]["url"] = SUPPORT
    step = {
        "boxes": {"blackbox": {"run_key": "native"}, "graybox": {"answer_blob": "saved"}},
        "sources": [
            {
                "action": "open_page",
                "action_index": 1,
                "result_index": 1,
                "url": SUPPORT,
                "status": "ok",
                "origin": "native result",
            }
        ],
    }
    data = {
        "graybox": {"design": {"provider": "openai"}},
        "web": {"native": {"web_search_calls": [other]}},
        "texts": {},
    }
    assert _observations(data, step, blobs, {}) == [
        {"url": PRICING, "read_id": "1.0", "reason": "unconfirmed_read"}
    ]
    data["graybox"]["design"]["provider"] = "anthropic"
    data["web"]["native"] = {"native_documents": [{"url": PRICING, "native_blob": digest}]}
    step["sources"] = [
        {"url": PRICING, "status": "caller_not_allowed"},
        {"url": PRICING, "status": "ok", "documents": {"original": {"extracted_blob": digest}}},
    ]
    first, failed = _observations(data, step, blobs, {})
    assert first["extracted"]["exact_match"]
    assert failed["reason"] == "read_failed"
    assert score("1.5GB and 5TB", "1.8GB and 12TB")["numbers"]["f1"] == 0
