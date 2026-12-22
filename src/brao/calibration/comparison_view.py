"""Publish the shared buyer-funnel viewer with the adapter for its saved observations."""

from pathlib import Path
from typing import Any, Literal

from brao.calibration.report_folder import publish_report

View = Literal["scenarios", "orders", "graybox"]


def publish_comparison(directory: Path, snapshot: dict[str, Any], view: View) -> None:
    assets = Path(__file__).parent

    def read(name: str) -> str:
        return (assets / name).read_text(encoding="utf-8")

    discovery, scripts, support, adapter = {
        "scenarios": (
            "scenario_discovery.html",
            ("comparison_ui.js", "comparison_groups.js"),
            "scenario_discovery.js",
            "scenario_funnel.js",
        ),
        "orders": (
            "comparison_patterns.html",
            ("funnel_views.js", "enumeration_view.js", "comparison_groups.js"),
            "",
            "order_funnel.js",
        ),
        "graybox": ("", ("comparison_ui.js", "agreement_view.js"), "", "graybox_funnel.js"),
    }[view]
    page_test = view == "graybox" and snapshot["graybox"]["design"]["comparison_kind"] == "ab"
    if page_test:
        scripts = (*scripts, "ab_sensitivity.js")
    html = (
        read("comparison_funnel.html")
        .replace(
            "{{FUNNEL_STYLE}}",
            read("comparison_funnel.css") + (read("ab_sensitivity.css") if page_test else ""),
        )
        .replace("{{AB_SENSITIVITY}}", read("ab_sensitivity.html") if page_test else "")
        .replace("{{DISCOVERY_VIEW}}", read(discovery) if discovery else "")
        .replace(
            "{{DISCOVERY_STYLE}}",
            read("scenario_discovery.css")
            if discovery
            else read("agreement_view.css")
            if view == "graybox"
            else "",
        )
        .replace(
            "{{COMPARISON_UI}}", "\n".join(read(name) for name in ("product_grades.js", *scripts))
        )
        .replace("{{PRIMARY_RESULTS}}", read("primary.js") if view != "graybox" else "")
        .replace("{{COMPARISON_SUPPORT}}", read(support) if support else "")
        .replace("{{COMPARISON_VIEW}}", read(adapter))
    )
    publish_report(directory, html, snapshot)
