from __future__ import annotations

import pytest

from brao.answer.shortlist import shortlist_names


def test_rank_order_and_deduplication() -> None:
    result = shortlist_names(
        {
            "shortlist": [
                {"vendor": "Elastic", "rank": 3},
                {"vendor": "Splunk", "rank": 1},
                {"vendor": "splunk", "rank": 2},
                {"vendor": "Sumo Logic", "rank": 4},
            ]
        }
    )
    assert result == ["Splunk", "Elastic", "Sumo Logic"]


def test_full_list_is_kept_before_vendor_matching() -> None:
    names = [f"Vendor {i}" for i in range(30)]
    assert shortlist_names({"shortlist": names}) == names


def test_empty_list_is_a_valid_answer() -> None:
    assert shortlist_names({"shortlist": []}) == []


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"shortlist": "Splunk"},
        {"vendors": [{"vendor": "Splunk", "rank": 1}]},
        {"shortlist": [{"vendor": "Splunk", "rank": True}]},
    ],
)
def test_unusable_list_returns_none(data) -> None:
    assert shortlist_names(data) is None
