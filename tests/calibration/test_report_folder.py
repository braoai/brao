import io
import json
from unittest.mock import Mock, patch

import pytest

from brao.calibration.report_folder import (
    publish_entry,
    publish_report,
    report_source,
    study_report_archive,
)
from brao.calibration.report_server import ReportHandler, published_files, serve_report
from brao.cli import main
from brao.errors import ConfigError
from tests.conftest import REPO_ROOT


def test_publish_refresh_and_resolve_without_reading_html(tmp_path):
    directory = tmp_path / "scenarios"
    template = "<script>{{REPORT_LOADER}}</script>"
    first = {"stage": "scenarios", "answer": "A unique saved reply"}
    publish_report(directory, template, first)
    document = directory / "report.json"
    viewer = directory / "funnel.html"
    html = viewer.read_bytes()
    assert first["answer"].encode() not in html
    assert b'fetch("./report.json"' in html
    assert json.loads(document.read_bytes()) == first
    assert all(report_source(p) == document for p in (directory, document, viewer, tmp_path))
    second = {**first, "answer": "Updated after another dialogue"}
    publish_report(directory, template, second)
    assert viewer.read_bytes() == html
    assert json.loads(document.read_bytes()) == second
    assert set(directory.iterdir()) == {viewer, document}
    publish_report(tmp_path / "another", template, {"stage": "another"})
    with pytest.raises(ConfigError, match="choose a report folder") as problem:
        report_source(tmp_path)
    assert "another" in str(problem.value)
    assert "scenarios" in str(problem.value)


def test_public_report_paths_follow_refresh_and_keep_selections(tmp_path):
    root = tmp_path / "custom root"
    archive = study_report_archive(root, "funnel")
    for number, (route, stage) in enumerate(
        [
            (("funnel",), "routes-a"),
            (("agreement", "whitebox"), "scenario-agreement-b"),
            (("agreement", "graybox"), "graybox-agreement-c"),
            (("ab", "fix-team-access"), "graybox-ab-d"),
            (("ab", "fix-pricing"), "scenario-page-e"),
            (("funnel",), "routes-f"),
        ]
    ):
        directory = archive / stage
        publish_report(directory, "<html>{{REPORT_LOADER}}</html>", {"stage": stage})
        entry = publish_entry(directory, *route)
        assert entry == root.joinpath(*route)
        assert entry.resolve() == directory
        assert not entry.readlink().is_absolute()
        assert report_source(entry).read_bytes() == (directory / "report.json").read_bytes()
        page, files = published_files(entry)
        assert files[page].samefile(entry / "funnel.html")
        if number == 0:
            assert report_source(root).samefile(entry / "report.json")
    assert {p.name for p in root.iterdir()} == {".runs", "funnel", "agreement", "ab"}
    assert json.loads((archive / "routes-a/report.json").read_text())["stage"] == "routes-a"
    with pytest.raises(ConfigError, match="choose a report folder") as problem:
        report_source(root)
    for name in (
        "funnel",
        "agreement/whitebox",
        "agreement/graybox",
        "ab/fix-pricing",
        "ab/fix-team-access",
    ):
        assert str(root / name) in str(problem.value)
    root.rename(tmp_path / "moved")
    assert json.loads((tmp_path / "moved/funnel/report.json").read_text())["stage"] == "routes-f"


def test_public_report_entry_preserves_existing_directory(tmp_path):
    stage = study_report_archive(tmp_path, "sample") / "routes-a"
    publish_report(stage, "", {})
    (tmp_path / "funnel").mkdir()
    with pytest.raises(ConfigError, match="existing file or directory"):
        publish_entry(stage, "funnel")
    assert not (tmp_path / "funnel").is_symlink()


def test_open_funnel_from_buyer_yaml_or_direct_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    study_dir = tmp_path / "studies/analytics"
    study_dir.mkdir(parents=True)
    study = study_dir / "my pilot.yaml"
    study.write_bytes((REPO_ROOT / "tests/fixtures/analytics/study.yml").read_bytes())
    # Only the YAML and the published reports travel with this study.
    root = tmp_path / "runs/analytics/checks"
    archive = study_report_archive(root, "splunk-eu-soc")
    for parts, stage in [(("agreement", "whitebox"), "agreement-1"), (("funnel",), "routes-2")]:
        publish_report(archive / stage, "", {"stage": stage})
        publish_entry(archive / stage, *parts)

    with (
        patch("brao.calibration.report_server.ThreadingHTTPServer") as server,
        patch("brao.calibration.report_server.webbrowser.open") as browser,
    ):
        server.return_value.server_port = 41234
        url = "http://127.0.0.1:41234/routes-2/funnel.html"
        assert main(["report", "open", "funnel", str(study.relative_to(tmp_path))]) == 0
        browser.assert_called_once_with(url)
        monkeypatch.chdir(root)
        for path in ("funnel", "funnel/report.json"):
            assert main(["report", "open", path, "--no-browser"]) == 0
        assert main(["report", "open", "funnel", str(study), "--no-browser"]) == 0
        assert capsys.readouterr().out.count(url) == 4
        browser.assert_called_once()


def test_open_study_funnel_explains_missing_or_other_study(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    study_dir = tmp_path / "studies/analytics"
    study_dir.mkdir(parents=True)
    study = study_dir / "pilot.yaml"
    study.write_bytes((REPO_ROOT / "tests/fixtures/analytics/study.yml").read_bytes())
    open_args = ["report", "open", "funnel", "studies/analytics/pilot.yaml"]
    assert main(open_args) == 2
    error = capsys.readouterr().err
    assert "no published funnel" in error
    assert "brao report funnel studies/analytics/pilot.yaml --stage scenarios" in error
    root = tmp_path / "runs/analytics/checks"
    assert not root.exists()
    other = study_report_archive(root, "other-study") / "routes-other"
    publish_report(other, "", {})
    publish_entry(other, "funnel")
    assert main(open_args) == 2
    assert "different study" in capsys.readouterr().err


def test_open_by_collection_preserves_legacy_link_and_requires_unambiguous_choice(tmp_path, capsys):
    study = tmp_path / "studies/analytics/study.yml"
    study.parent.mkdir(parents=True)
    study.write_bytes((REPO_ROOT / "tests/fixtures/analytics/study.yml").read_bytes())
    root = tmp_path / "runs/analytics/checks"
    archive = study_report_archive(root, "splunk-eu-soc")
    with patch("brao.calibration.report_server.serve_report") as serve:
        for folder, stage in (
            ("enumerate", "orders-a"),
            ("scenarios", "routes-b"),
        ):
            publish_report(archive / stage, "<html>{{REPORT_LOADER}}</html>", {"stage": stage})
            publish_entry(archive / stage, folder)
            assert main(["report", "open", folder, str(study)]) == 0
            assert serve.call_args.args[0].resolve() == archive / stage
            if folder == "enumerate":
                publish_entry(archive / stage, "funnel")
                assert main(["report", "open", "funnel", str(study)]) == 0
                assert report_source(root).samefile(archive / stage / "report.json")
        serve.reset_mock()
        assert main(["report", "open", "funnel", str(study)]) == 2
        serve.assert_not_called()
        message = capsys.readouterr().err
        for folder in ("enumerate", "scenarios"):
            assert f"brao report open {folder} " in message
        assert (root / "funnel").resolve() == archive / "orders-a"


@pytest.mark.parametrize("folder", ["enumerate", "scenarios"])
def test_open_and_preserve_both_modes_after_a_flat_publication(tmp_path, capsys, folder):
    study = tmp_path / "studies/analytics/study.yml"
    study.parent.mkdir(parents=True)
    study.write_bytes((REPO_ROOT / "tests/fixtures/analytics/study.yml").read_bytes())
    root = tmp_path / "runs/analytics/checks"
    archive = study_report_archive(root, "splunk-eu-soc")
    old, new = archive / "original", archive / "new"
    buyer = {"buyer_mode": "adaptive"}
    publish_report(old, "", {"design": buyer})
    publish_entry(old, folder)
    original = (old / "report.json").read_bytes()
    publish_report(new, "", {"design": {"buyer_mode": "scripted"}})
    publish_entry(new, folder, "scripted")
    assert (old / "report.json").read_bytes() == original
    with patch("brao.calibration.report_server.serve_report") as serve:
        args = ["report", "open", folder, str(study)]
        assert main(args) == 2
        serve.assert_not_called()
        message = capsys.readouterr().err
        for mode, directory in (("adaptive", old), ("scripted", new)):
            assert f"--buyer-mode {mode}" in message
            assert main([*args, "--buyer-mode", mode]) == 0
            assert serve.call_args.args[0].resolve() == directory
            assert not (root / folder / mode).readlink().is_absolute()
        assert main(["report", "open", "funnel", str(study), "--buyer-mode", "adaptive"]) == 0
        assert serve.call_args.args[0].resolve() == old
    for location in (root, root / folder):
        with pytest.raises(ConfigError, match="choose a report folder"):
            report_source(location)


def test_legacy_funnel_matches_only_the_recorded_collection_and_buyer(tmp_path):
    from brao.calibration.order_snapshot import ORDER_SCHEMA
    from brao.calibration.report_folder import study_funnel

    study = tmp_path / "studies/analytics/study.yml"
    study.parent.mkdir(parents=True)
    study.write_bytes((REPO_ROOT / "tests/fixtures/analytics/study.yml").read_bytes())
    folder = tmp_path / "runs/analytics/checks/funnel"
    publish_report(folder, "", {"schema": ORDER_SCHEMA, "design": {"buyer_mode": "scripted"}})
    assert study_funnel(study, "enumerate", "scripted") == folder
    for collection, mode in (("enumerate", "adaptive"), ("scenarios", "scripted")):
        with pytest.raises(ConfigError, match="no published funnel"):
            study_funnel(study, collection, mode)


def test_mode_publication_leaves_unrelated_directory_and_links_untouched(tmp_path):
    archive = study_report_archive(tmp_path, "sample")
    directory = archive / "routes-scripted"
    publish_report(directory, "", {"design": {"buyer_mode": "scripted"}})
    other = tmp_path / "unrelated"
    publish_report(other, "", {"design": {"buyer_mode": "adaptive"}})
    (tmp_path / "scenarios").symlink_to(other, target_is_directory=True)
    with pytest.raises(ConfigError, match="different study"):
        publish_entry(directory, "scenarios", "scripted")
    assert (tmp_path / "scenarios").resolve() == other
    assert not (other / "scripted").exists()


def test_local_viewer_serves_fresh_files_and_only_linked_reports(tmp_path):
    stage = tmp_path / "smoke"
    unknown = tmp_path / "unrelated"
    for folder in (stage, unknown, tmp_path / "control"):
        publish_report(folder, "<html>{{REPORT_LOADER}}</html>", {"control_graph": folder == stage})
    (stage / "study.yml").write_text("private study settings")
    route, files = published_files(stage)

    def request(method, url):
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(f"{method} {url} HTTP/1.0\r\n\r\n".encode())
        result = bytearray()
        sock.sendall.side_effect = result.extend
        ReportHandler(sock, ("127.0.0.1", 42), Mock(), files=files)
        return result.partition(b"\r\n\r\n")[::2]

    headers, body = request("GET", route)
    assert b"200 OK" in headers
    assert b"no-store" in headers
    assert body == (stage / "funnel.html").read_bytes()
    headers, body = request("HEAD", route)
    assert b"200 OK" in headers
    assert not body
    for target in ["/smoke/study.yml", "/unrelated/report.json", "/", "/smoke/../study.yml"]:
        assert b"404" in request("GET", target)[0]
    assert b"200 OK" in request("GET", "/control/funnel.html")[0]
    publish_report(stage, "<html>{{REPORT_LOADER}}</html>", {"starts": 6})
    headers, body = request("GET", "/smoke/report.json?t=1")
    assert b"application/json" in headers
    assert json.loads(body) == {"starts": 6}


@pytest.mark.parametrize("launch", [True, False])
def test_open_uses_loopback_and_respects_browser_choice(tmp_path, launch):
    directory = tmp_path / "saved report"
    publish_report(directory, "", {"stage": "named"})
    with (
        patch("brao.calibration.report_server.ThreadingHTTPServer") as server,
        patch("brao.calibration.report_server.webbrowser.open") as browser,
    ):
        server.return_value.server_port = 41234
        output = []
        serve_report(directory / "report.json", launch_browser=launch, echo=output.append)
        assert server.call_args.args[0] == ("127.0.0.1", 0)
        url = "http://127.0.0.1:41234/saved%20report/funnel.html"
        assert url in output[0]
        if launch:
            browser.assert_called_once_with(url)
        else:
            browser.assert_not_called()
        server.return_value.serve_forever.assert_called_once()


def test_previous_order_directory_reads_until_each_mode_is_republished(tmp_path):
    study = tmp_path / "studies/analytics/study.yml"
    study.parent.mkdir(parents=True)
    study.write_bytes((REPO_ROOT / "tests/fixtures/analytics/study.yml").read_bytes())
    root = tmp_path / "runs/analytics/checks"
    legacy = root / "per_order"
    with patch("brao.calibration.report_server.serve_report") as serve:
        for mode in ("adaptive", "scripted"):
            publish_report(legacy / mode, "", {"design": {"buyer_mode": mode}})
            assert main(["report", "open", "enumerate", str(study), "--buyer-mode", mode]) == 0
            assert serve.call_args.args[0] == legacy / mode
        new = root / "enumerate" / "adaptive"
        publish_report(new, "", {"design": {"buyer_mode": "adaptive"}})
        for mode, folder in (("adaptive", new), ("scripted", legacy / "scripted")):
            assert main(["report", "open", "enumerate", str(study), "--buyer-mode", mode]) == 0
            assert serve.call_args.args[0] == folder
