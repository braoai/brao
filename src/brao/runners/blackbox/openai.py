"""ChatGPT-class model with OpenAI's built-in web search (Responses API).

Per the current docs (checked 2026-12-17) and the installed SDK `openai` 3.46:
- tool `{"type": "web_search", "user_location": {type: approximate,
  country}}`; page reading (open_page / find_in_page) is part of the tool;
- `action.sources` lists consulted URLs. Optional `results` belong to individual calls
  and can include text for search, opening a page and finding text within a page;
- `reasoning={"effort": ...}`; no temperature; `store=False`;
- only `search` actions are billed as web-search calls (`tool_usage.web_search.num_requests` when
  reported, else the search actions counted here).
Docs: https://developers.openai.com/api/docs/guides/tools-web-search
      https://developers.openai.com/api/reference/resources/responses/methods/create
"""

from __future__ import annotations

from typing import Any

from brao.budget.pricing import Usage
from brao.llm.base import LLMError
from brao.llm.openai import create_response, openai_client, response_text, response_usage
from brao.runners.blackbox.base import RUN_TIMEOUT_S, Action, BlackBoxResult
from brao.storage.ledger import Citation


class OpenAIBlackBox:
    provider = "openai"
    localized = True
    response_include = ("web_search_call.action.sources", "web_search_call.results")

    def __init__(
        self,
        *,
        model: str,
        effort: str,
        api_key_env: str = "OPENAI_API_KEY",
        client: Any = None,
    ) -> None:
        self.model = model.removeprefix("openai/")
        self.item = f"openai/{self.model}"
        self.effort = effort
        self.api_key_env = api_key_env
        self._client = client

    async def run(
        self, prompt: str, *, location: str | None, history: list[dict[str, Any]] | None = None
    ) -> BlackBoxResult:
        if self._client is None:
            self._client = openai_client(self.api_key_env, timeout=RUN_TIMEOUT_S, retries=0)
        tool: dict[str, Any] = {"type": "web_search"}
        if location:
            tool["user_location"] = {"type": "approximate", "country": location}
        response = await create_response(
            self._client,
            model=self.model,
            input=[*history, {"role": "user", "content": prompt}] if history else prompt,
            tools=[tool],
            include=list(self.response_include),
            reasoning={"effort": self.effort},
        )
        result = BlackBoxResult(text="", model=response.model)
        record = response_usage(response, self.item)  # usage first: the call is billed
        result.usage = [record] if record else []
        try:
            searches = _search_units(response)
            if searches:
                result.usage.append(Usage("tool", "openai", "openai_web_search", units=searches))
            # Preserve the distinction between absent, null and empty results. Some
            # SDK versions carry this field as extra data on a web_search_call.
            result.raw.append(response.model_dump(mode="json", exclude_unset=True))
            # Requesting additional evidence must not add another copy of website
            # text to subsequent billable inputs. Keep the existing stateless
            # history, including every call, action, source, citation and phase.
            output = response.model_dump(mode="json", exclude_none=True)["output"]
            for block in output:
                if block.get("type") == "web_search_call":
                    block.pop("results", None)
            result.turn_messages = [
                {"role": "user", "content": prompt},
                *output,
            ]
            result.text = response_text(response, tuple(result.usage))
            for item in response.output:
                if item.type == "message":
                    for part in item.content:
                        for note in getattr(part, "annotations", None) or []:
                            if note.type == "url_citation":
                                result.citations.append(Citation(note.url, "answer", note.title))
                elif item.type == "web_search_call" and item.action is not None:
                    _action(item.action, result)
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(
                f"unreadable OpenAI response ({type(exc).__name__}): {exc}",
                usage=tuple(result.usage),
                cost_unknown=record is None,
            ) from exc
        if not result.text:
            raise LLMError("empty answer", usage=tuple(result.usage), cost_unknown=record is None)
        return result


def _action(action: Any, result: BlackBoxResult) -> None:
    kind = action.type
    if kind == "search":
        queries = list(getattr(action, "queries", None) or [])
        query = getattr(action, "query", None)
        if query and query not in queries:
            queries.insert(0, query)
        for q in queries or [None]:
            result.actions.append(Action("search", query=q))
        for source in getattr(action, "sources", None) or []:
            url = getattr(source, "url", None)
            if url:
                result.citations.append(Citation(url, "search_result", None))
    elif kind == "open_page":
        url = getattr(action, "url", None)
        result.actions.append(Action("open_page", url=url))
        if url:
            result.citations.append(Citation(url, "fetched", None))
    elif kind == "find_in_page":
        result.actions.append(
            Action("find_in_page", query=getattr(action, "pattern", None), url=action.url)
        )


def _search_units(response: Any) -> int:
    tool_usage = getattr(response, "tool_usage", None)
    web = getattr(tool_usage, "web_search", None)
    reported = getattr(web, "num_requests", None)
    if reported is not None:
        return int(reported)
    return sum(
        1
        for out in response.output
        if out.type == "web_search_call" and getattr(out.action, "type", None) == "search"
    )
