"""Buyer reports distinguish absence, missing evidence, and provider capabilities."""

import json

import pytest

from brao.calibration.buyer_web import reply_evidence, web_counts
from brao.config.category import EntityRegistry, Vendor
from brao.storage.blobs import BlobStore
from brao.vendors.match import VendorMatcher


@pytest.fixture
def trace(tmp_path):
    blobs = BlobStore.local(tmp_path)
    registry = EntityRegistry(
        vendors=[
            Vendor(id="acme", name="Acme", domains=["acme.com"]),
        ]
    )
    matcher = VendorMatcher(registry)

    def put(value):
        return blobs.put(json.dumps(value), "application/json").sha256

    def native(provider, raw, actions=(), *, response_include=(), **urls):
        span = {"actions": len(actions), "citations": sum(len(v) for v in urls.values())}
        if response_include:
            span["response_include"] = response_include
        if raw is not None:
            span["raw_blob"] = put([raw])
        return reply_evidence(
            provider,
            "bb",
            {"bb.run": [span], "bb.action": list(actions)},
            urls,
            blobs,
            matcher,
            "acme",
        )

    def white(transcript, web, **urls):
        return reply_evidence(
            "openai",
            "wb",
            {
                "wb.result": [{"transcript_blob": put(transcript)}],
                "wb.web": [s | {"evidence_blob": put(receipt)} for s, receipt in web],
            },
            urls,
            blobs,
            matcher,
            "acme",
        )

    return native, white, put


def test_native_observed_queries_sources_and_citations_are_separate(trace):
    native, _, _ = trace
    url = "https://docs.acme.com/product"
    action = {"type": "search", "queries": ["Acme distributors"], "sources": [{"url": url}]}
    raw = {"output": [{"type": "web_search_call", "action": action, "status": "completed"}]}
    recorded = [{"kind": "search", "query": "Acme distributors"}]
    e = native("openai", raw, recorded, search_result=[{"url": url}])
    assert e["signals"] == {
        "searched": True,
        "query": True,
        "source": True,
        "requested": False,
        "returned": None,
        "linked": False,
        "external_link": False,
        "external_mention": False,
    }
    assert e["sources"][0]["company"]
    assert e["search_calls"][0]["source_indices"] == [0]
    assert e["actions"][0]["query"] == "Acme distributors"
    del action["sources"]
    assert native("openai", raw, recorded)["signals"]["source"] is None
    absent = native("openai", {"output": [{"type": "message", "content": []}]})
    assert absent["signals"]["source"] is False
    assert absent["signals"]["searched"] is False
    assert native("openai", None)["signals"]["searched"] is None


def test_native_openai_result_order_and_public_fields(trace):
    native, _, _ = trace
    url = "https://acme.com/pricing"
    other = "https://other.example/"
    query = {"type": "search", "queries": ["pricing"], "sources": [{"url": other}]}
    action = {"type": "open_page", "url": url}
    result = {"type": "text_result", "url": url, "title": "Price", "snippet": "€20"}
    call = {"type": "web_search_call", "status": "completed", "id": "private"}
    output = [
        {**call, "action": query, "results": [result, {"url": other}]},
        {
            **call,
            "action": action,
            "results": [
                {**result, "snippet": "", "private": "omit"},
                {
                    "type": "image_result",
                    "image": "omit",
                    "url": "data:image/png;base64,omit",
                    "snippet": "data:image/png;base64,omit",
                },
                {"type": "image_result", "url": other + "?utm_term=a#b", "title": "Photo"},
                {"snippet": "sk-" + "A" * 24},
            ],
        },
        {**call, "action": action, "results": []},
        {**call, "action": action, "results": None},
        {**call, "action": action},
    ]
    evidence = native(
        "openai",
        {"output": output},
        [{"kind": "search", "query": "pricing"}] + [{"kind": "open_page", "url": url}] * 4,
        search_result=[{"url": other}],
        fetched=[{"url": url}],
    )
    search, opened, empty, missing, absent = evidence["web_search_calls"]
    assert search == {
        "status": "completed",
        "action": query,
        "results": [{**result, "snippet_chars": 3}, {"url": other}],
    }
    assert opened["results"] == [
        {**result, "snippet": "", "snippet_chars": 0},
        {"type": "image_result"},
        {"type": "image_result", "url": other + "?utm_term=a#b", "title": "Photo"},
        {"snippet": "[REDACTED]", "snippet_chars": 10},
    ]
    assert empty["results"] == []
    assert missing["results"] is None
    assert "results" not in absent
    assert evidence["signals"]["source"] is False
    assert evidence["signals"]["requested"] is True
    assert evidence["signals"]["returned"] is None
    assert evidence["signals"]["linked"] is False


def test_openai_capture_absence_and_failed_call(trace):
    native, _, _ = trace
    raw = {"output": [{"type": "message", "content": []}]}
    capture = ["web_search_call.results"]
    assert "web_search_calls" not in native("openai", raw)
    assert "web_search_calls" not in native("openai", None, response_include=capture)
    assert native("openai", raw, response_include=capture)["web_search_calls"] == []
    raw["output"].extend(
        [
            {
                "type": "web_search_call",
                "action": {"type": "search"},
                "results": [{"snippet": "ok"}],
            },
            {"type": "web_search_call", "status": "failed"},
        ]
    )
    evidence = native("openai", raw, response_include=capture)
    assert evidence["web_search_calls"][0]["results"][0]["snippet"] == "ok"
    assert evidence["web_search_calls"][1]["status"] == "failed"
    assert evidence["signals"]["searched"] is None


def test_native_page_request_does_not_imply_readable_text(trace):
    native, _, _ = trace
    url = "https://acme.com/"
    raw = {
        "output": [
            {
                "type": "web_search_call",
                "status": "completed",
                "action": {"type": "open_page", "url": url},
            }
        ]
    }
    e = native(
        "openai",
        raw,
        [{"kind": "open_page", "url": url}],
        fetched=[{"url": url}],
        answer=[{"url": url}],
    )
    assert e["signals"]["requested"] is True
    assert e["signals"]["returned"] is None
    assert e["signals"]["linked"] is True
    assert not e["returned_pages"]


def test_gemini_hidden_inventory_and_anthropic_return(trace):
    native, _, _ = trace
    url = "https://acme.com/"
    steps = [
        {"type": "google_search_call", "arguments": {"queries": ["supplier"]}},
        {"type": "url_context_call", "arguments": {"urls": [url]}},
        {"type": "url_context_result", "result": [{"url": url, "status": "success"}]},
    ]
    e = native(
        "google",
        {"steps": steps},
        [{"kind": "search", "query": "supplier"}, {"kind": "fetch", "url": url}],
        fetched=[{"url": url}],
        answer=[{"url": url}],
    )
    assert e["signals"]["source"] is None
    assert e["search_calls"][0]["source_indices"] is None
    assert e["signals"]["returned"] is True
    assert e["signals"]["linked"] is True
    raw = {
        "content": [
            {"type": "server_tool_use", "name": "web_fetch", "id": "r", "input": {"url": url}},
            {"type": "web_fetch_tool_result", "tool_use_id": "r", "content": {"url": url}},
        ]
    }
    e = native("anthropic", raw, [{"kind": "fetch", "url": url}], fetched=[{"url": url}])
    assert e["signals"]["returned"] is True
    assert e["signals"]["linked"] is False
    raw["content"].pop()
    assert native("anthropic", raw, [{"kind": "fetch", "url": url}])["signals"]["returned"] is None


@pytest.mark.parametrize("name", ["read_page", "web_fetch"])
def test_client_fetch_counts_its_own_receipt(tmp_path, name):
    blobs = BlobStore.local(tmp_path)
    matcher = VendorMatcher(
        EntityRegistry(vendors=[Vendor(id="acme", name="Acme", domains=["acme.com"])])
    )
    url = "https://acme.com/"
    call = {"type": "tool_use", "id": "read", "name": name, "input": {"url": url}}
    receipt = {
        "url": url,
        "tool_use_id": "read",
        "status": "ok",
        "returned": True,
        "original_fragment_blob": blobs.put("Example page", "text/plain").sha256,
    }

    def observe():
        raw = [{"content": [call]}, {"brao_page_reads": [receipt]}]
        run = {
            "raw_blob": blobs.put(json.dumps(raw), "application/json").sha256,
            "actions": 0,
            "citations": 0,
        }
        return reply_evidence(
            "anthropic", "graybox", {"graybox.run": [run]}, {}, blobs, matcher, "acme"
        )

    evidence = observe()
    assert evidence["signals"]["requested"] is True
    assert evidence["signals"]["returned"] is True
    assert evidence["signals"]["external_mention"] is False
    assert evidence["signals"]["external_link"] is False
    assert len(evidence["returned_pages"]) == 1
    receipt.update(tool_use_id="elsewhere")
    assert observe()["signals"]["returned"] is None
    call["input"]["url"] = url + "Café"
    receipt.update(
        tool_use_id="read", url=url + "Caf%C3%A9", final_url="https://other.example.com/doc"
    )
    redirected = observe()
    assert redirected["signals"]["requested"] is True
    assert redirected["signals"]["returned"] is False
    assert redirected["returned_pages"][0]["url"] == receipt["final_url"]


def test_whitebox_search_error_redirect_and_link(trace):
    _, white, put = trace
    domain = "https://acme.com/"
    transcript = [
        {
            "role": "assistant",
            "tool_calls": [{"function": {"name": kind}} for kind in ("search", "fetch")],
        }
    ]
    events = [
        (
            {
                "kind": "unused",
                "tool": "search",
                "value": "suppliers",
                "status": "error",
                "position": 0,
            },
            {
                "http_status": 400,
                "error": "search_http_status:400",
                "raw_blob": put({"message": "Not enough credits"}),
            },
        ),
        (
            {"tool": "fetch", "value": domain, "status": "robots_unknown", "position": 1},
            {"robots": [{"robots_error": "DNS unavailable"}]},
        ),
    ]
    e = white(transcript, events, answer=[{"url": domain}])
    assert e["signals"] == {
        "searched": True,
        "query": False,
        "source": None,
        "requested": True,
        "returned": False,
        "linked": True,
    }
    assert "Not enough credits" in e["actions"][0]["error"]
    assert e["actions"][1]["error"] == "DNS unavailable"
    events[1] = (
        {"tool": "fetch", "value": "https://other.com", "status": "ok", "position": 1},
        {"received_chars": 82, "final_url": domain},
    )
    e = white(transcript, events)
    assert e["signals"]["requested"] is False
    assert e["signals"]["returned"] is True
    assert e["return_basis"] == "readable_text"
    assert white(transcript, [])["signals"]["source"] is None


def test_whitebox_checks_the_returned_result_urls_without_requiring_a_page_request(trace):
    _, white, _ = trace
    transcript = [{"role": "assistant", "tool_calls": [{"function": {"name": "search"}}]}]
    event = {"tool": "search", "value": "order entry software", "status": "ok"}
    for url, expected in [
        ("https://docs.acme.com/orders", True),
        ("https://other.org/acme", False),
    ]:
        e = white(transcript, [(event, {"hits": [{"url": url}]})])
        assert e["signals"]["source"] is expected
        assert e["signals"]["requested"] is False


def test_shared_prefix_and_unknowns_in_pointwise_web_interval():
    result = web_counts(["a", "a", "b"], {"a": {"signals": {"source": True}}}, 90)
    assert result["source"]["yes"] == result["source"]["known"] == 1
    assert result["source"]["unknown"] == 1
    assert result["source"]["interval_pct"][1] == 100
    assert "interval_pct" not in result["returned"]


def test_returned_text_links_exclude_self_and_do_not_leak_the_document(trace):
    native, _, _ = trace
    source = "https://rival.example.org/compare"
    dest = "https://acme.com/pricing"
    document = {
        "type": "text",
        "data": f"Private copy [pricing]({dest}) [same page]({source}#intro)",
    }
    raw = {
        "content": [
            {
                "type": "server_tool_use",
                "id": "read",
                "name": "web_fetch",
                "input": {"url": source},
            },
            {
                "type": "web_fetch_tool_result",
                "tool_use_id": "read",
                "content": {
                    "type": "web_fetch_result",
                    "url": source,
                    "content": {"type": "document", "source": document},
                },
            },
        ]
    }

    def read():
        return native(
            "anthropic", raw, [{"kind": "fetch", "url": source}], fetched=[{"url": source}]
        )

    result = read()
    assert result["external_links"] == [{"url": dest, "from_url": source}]
    assert result["signals"]["external_link"] is True
    assert result["signals"]["external_mention"] is False
    document["data"] = "Acme wins"
    assert read()["signals"]["external_mention"] is True
    assert read()["signals"]["external_link"] is False
    assert result["complete"]["external_links"]
    assert "Private copy" not in json.dumps(result)
    document.update(type="base64", data="JVBER...")
    assert read()["complete"]["external_links"] is False

    assert read()["signals"]["external_mention"] is None
    assert read()["signals"]["external_link"] is None


@pytest.mark.parametrize("kind", ["open_page", "find_in_page"])
def test_openai_external_evidence_is_scoped_to_attributed_page_text(trace, kind):
    native, _, _ = trace
    src = "https://review.org/list"
    dest = "https://acme.com/products"

    def read(url, text, *, source=src, kind=kind):
        call = {
            "type": "web_search_call",
            "status": "completed",
            "action": {"type": kind, "url": source},
            "results": [{"url": url, "snippet": text}],
        }
        return native("openai", {"output": [call]}, [{"kind": kind, "url": source}])

    both = read(src, f"[Acme]({dest})")
    assert both["signals"]["external_mention"]
    assert both["signals"]["external_link"]
    assert both["third_party_pages"] == [{"url": src, "mention": True, "links": [dest]}]
    assert read(src, dest)["signals"]["external_mention"] is False
    assert (
        read(src, "[click](/products/acme) https://foo.org/?x[]=acme")["signals"][
            "external_mention"
        ]
        is False
    )
    assert read(src, "AcmeCorp")["signals"]["external_mention"] is False
    assert read(dest, "Acme", source=dest)["signals"]["external_mention"] is False
    assert read(src, "Acme", kind="search")["signals"]["external_mention"] is False
    assert read(dest, "Acme")["signals"]["external_mention"] is None


def test_partial_trace_preserves_positive_external_evidence(trace):
    native, _, _ = trace
    src = "https://review.org:8443/list"
    call = {
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "open_page", "url": src},
        "results": [{"url": src, "snippet": "Acme"}],
    }
    event = native("openai", {"output": [call, {"type": "web_search_call", "status": "failed"}]})
    assert event["signals"]["external_mention"] is True
    assert event["signals"]["external_link"] is None
