"""Public robots audit using an offline HTTP transport and the study calibration."""

import json

import httpx2

from brao.cli import main
from brao.web import commands
from brao.web.fetch import Fetcher
from brao.web.http import PublicHTTP


def test_audit_uses_page_path_for_each_agent_and_measures_brao_access(kit, tmp_path, monkeypatch):
    fetched = []

    async def resolve(_host, _port):
        return ["8.8.8.8"]

    def respond(request):
        fetched.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx2.Response(
                200, text="User-agent: Claude-SearchBot\nDisallow: /docs/\nUser-agent: *\nAllow: /"
            )
        if request.url.path == "/docs/retention.md":
            return httpx2.Response(
                200, headers={"content-type": "text/markdown"}, text="# Retention\n\n30 days"
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/html"},
            text="<article><h1>Retention</h1><p>"
            + "Storage options for this product. " * 500
            + "</p></article>",
        )

    def fetcher(config, blobs, **kwargs):
        http = PublicHTTP(
            user_agent=config.user_agent,
            resolver=resolve,
            transport=httpx2.MockTransport(respond),
            per_domain_rps=10000,
        )
        return Fetcher(config, blobs, http=http, **kwargs)

    monkeypatch.setattr(commands, "Fetcher", fetcher)
    out = tmp_path / "availability.json"
    assert (
        main(
            [
                "web",
                "audit",
                str(kit.parent / "analytics/study.yml"),
                "https://example.com/docs/retention",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    data = json.loads(out.read_text())
    assert fetched == ["/robots.txt", "/docs/retention"]
    assert data["status"] == "ok"
    assert data["http_status"] == 200
    assert data["received_chars"] > 12_000
    assert data["received_chars"] == data["document"]["extracted_chars"]
    assert data["truncated"] is False
    policies = {p["token"]: p for p in data["robots"][0]["policies"]}
    assert policies["OAI-SearchBot"]["allowed"] is True
    assert policies["Claude-SearchBot"]["allowed"] is False
    assert policies["Claude-SearchBot"]["rule"] == "/docs/"
    assert "provider_access" not in data
    assert data["document"]["media_type"] == "text/html"

    fetched.clear()
    url = "https://example.com/docs/retention.md"
    study = str(kit.parent / "analytics/study.yml")
    assert main(["web", "audit", study, url, "--out", str(out), "--page-chars", "8"]) == 0
    data = json.loads(out.read_text())
    assert fetched == ["/robots.txt", "/docs/retention.md"]
    assert data["status"] == "ok"
    assert data["document"]["media_type"] == "text/markdown"
    assert data["document"]["extracted_chars"] == len("# Retention\n\n30 days")
    assert data["received_chars"] == 8
    assert data["truncated"] is True
