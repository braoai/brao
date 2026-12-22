from __future__ import annotations

import pytest


def test_frozen_length_assignment_is_shared_seeded_and_independent_of_row_order():
    from copy import deepcopy

    from brao.category.intents import Intent, IntentError, draw_shortlist_counts, neutral_wording
    from brao.config.category import ShortlistRequest

    policy = ShortlistRequest(min=2, max=5, unspecified_probability=0.5)
    items = [
        Intent(f"case_{n}", "curated", {}, [], ["Compare vendors.", "Which products fit?"])
        for n in range(12)
    ]
    originals = deepcopy(items)
    reversed_items = list(reversed(deepcopy(items)))
    draw_shortlist_counts(items, policy, 41)
    draw_shortlist_counts(reversed_items, policy, 41)
    assert [i.to_json() for i in items] == [i.to_json() for i in reversed(reversed_items)]
    counts = {n for i in items for n in i.requested_counts}
    assert None in counts
    assert len(counts) > 2
    for before, after in zip(originals, items, strict=True):
        for base, text, n in zip(before.texts, after.texts, after.requested_counts, strict=True):
            assert text == (base if n is None else f"{base}\n\nPlease recommend {n} options.")
        assert after.request_policy == policy.model_dump()
    neutral_wording("We have two Analytics tools and need 90 days of retention.")
    for constrained in [
        "Can you recommend three Analytics products?",
        "Top-3 vendors?",
        "Please list 2–4 options.",
    ]:
        with pytest.raises(IntentError, match="existing shortlist count"):
            neutral_wording(constrained)
