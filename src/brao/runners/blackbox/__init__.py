"""Black box: the provider's own agent (official API + built-in web search), no system prompt."""

from brao.runners.blackbox.base import Action, BlackBoxResult, BlackBoxRunner

__all__ = ["Action", "BlackBoxResult", "BlackBoxRunner"]
