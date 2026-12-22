"""Names of the search modes displayed in buyer study reports."""

NATIVE_SEARCH = "bb (native search)"
SIMULATED_SEARCH = "wb (simulated search)"
SEARCH_MODE_LABELS = {
    "bb": NATIVE_SEARCH,
    "wb": SIMULATED_SEARCH,
    "graybox": "graybox (simulated search on native sources)",
}
SEARCH_MODE_PAIR = f"{NATIVE_SEARCH} / {SIMULATED_SEARCH}"


def search_mode_label(arm: str) -> str:
    return SEARCH_MODE_LABELS.get(arm, arm)
