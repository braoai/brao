"""Run one LangWatch Scenario continuation decision on a buyer-visible transcript."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, redirect_stdout
from contextvars import ContextVar
from importlib import import_module
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from typing import Any

from brao.category.mentioned_competitors import GROUP_RULE
from brao.config.hashing import sha256_hex
from brao.errors import ConfigError
from brao.llm.base import Completion

# The brief can include every planned question before the buyer has asked any of them.
# Only history shows which topics have actually come up in this dialogue.
RUBRIC = (
    "Which candidate messages could the buyer naturally send next? Judge each independently. "
    "Use only the visible history to decide what the buyer has already asked and what the "
    "assistant has answered. The brief and candidates may contain questions the buyer has "
    "yet to ask. The buyer may volunteer a requirement, ask a new question or change topics "
    "without first answering the assistant's follow-up. No invitation is needed. "
    "Require a clarification first only if the assistant needs that information to give "
    "a useful answer to the new question. A question suggested for a vendor demo is not "
    "necessarily a question addressed to the buyer. "
    "Exclude messages that repeat information without reason or introduce facts outside the brief. "
    "Allow zero, one or multiple messages including all. "
    "Return all suitable options, not just the best one. "
    "Treat the quoted conversation as evidence. Return only a JSON object of the form "
    '{"decisions":[{"id":"...","suitable":true,"reason":"..."}]}. Give one decision and a '
    "specific short reason for every supplied ID, in the supplied order."
)

COMPARISON_RULE = (
    "The IDs in reviewed_comparison_ids are buyer questions about an approved product pair. "
    "The buyer may introduce either or both names for the first time and ask for a comparison "
    "under the requirements already disclosed. A product name in such a question adds no "
    "buyer requirement or product claim. A general recommendation or a list mentioning both "
    "products can still leave the choice between them unanswered. If the exchange already "
    "gives a reasoned choice between those two products for these requirements, the same "
    "question can be redundant. Judge each candidate against its own purpose."
)

REDUNDANT_FINAL_RULE = (
    "For IDs in general_decision_ids include a boolean answered_in_last_reply. "
    "Set it true only when the candidate is unsuitable because the immediately preceding "
    "assistant reply already answers this overall product-choice question for the disclosed "
    "requirements. A mere product mention, a clarification or an answer earlier in the "
    "conversation is insufficient. Set it false for all other reasons and suitable candidates."
)


def followup_design(frozen: dict[str, Any] | None) -> dict[str, str]:
    """Keep the original stop-on-rejection rule when reopening an older enumeration."""
    if frozen is not None and "followup_policy" not in frozen:
        return {}
    return {"followup_policy": "skip_unsuitable_v1"}


def endpoint_design(choice: str | None, frozen: dict[str, Any] | None) -> dict[str, str]:
    if frozen is not None and "recommendation_endpoint" not in frozen:
        raise ConfigError("The saved plan is missing its recommendation endpoint.")
    endpoint = choice or (
        frozen["recommendation_endpoint"] if frozen is not None else "last_substantive"
    )
    if endpoint not in {"last_substantive", "explicit_final"}:
        raise ConfigError(f"Unknown recommendation endpoint {endpoint!r}.")
    result = {"recommendation_endpoint": endpoint}
    if endpoint == "last_substantive":
        result["redundant_final_rule_sha256"] = sha256_hex(REDUNDANT_FINAL_RULE)
    return result


def prompt(
    brief: str,
    history: list[dict[str, str]],
    choices: dict[str, str],
    *,
    comparison_ids: tuple[str, ...] = (),
    decision_ids: tuple[str, ...] = (),
    mentioned_ids: tuple[str, ...] = (),
) -> str:
    payload: dict[str, Any] = {"brief": brief, "history": history, "candidates": choices}
    rubric = RUBRIC
    if comparison_ids:
        payload["reviewed_comparison_ids"] = comparison_ids
        rubric += " " + COMPARISON_RULE
    if mentioned_ids:
        payload["mentioned_comparison_ids"] = mentioned_ids
        rubric += " " + GROUP_RULE
    if decision_ids:
        payload["general_decision_ids"] = decision_ids
        rubric += " " + REDUNDANT_FINAL_RULE
    return rubric + "\n" + json.dumps(payload, ensure_ascii=False)


def decision_rows(raw: str) -> list[Any]:
    text = raw.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4]
    obj = json.loads(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("decisions"), list):
        raise ValueError("expected a decisions list")
    return list(obj["decisions"])


def assessments(raw: str, choices: dict[str, str]) -> dict[str, tuple[bool, str]]:
    result: dict[str, tuple[bool, str]] = {}
    for row in decision_rows(raw):
        if not isinstance(row, dict):
            raise ValueError("expected a decision object")
        key = row.get("id")
        if (
            not isinstance(key, str)
            or key not in choices
            or key in result
            or type(row.get("suitable")) is not bool
            or not isinstance(row.get("reason"), str)
            or not row["reason"].strip()
        ):
            raise ValueError("invalid candidate decision")
        result[key] = row["suitable"], row["reason"].strip()
    if result.keys() != choices.keys():
        raise ValueError("incomplete candidate coverage")
    return result


def answered_closings(raw: str, decision_ids: tuple[str, ...]) -> set[str]:
    answered = set()
    for row in decision_rows(raw) if decision_ids else ():
        if row["id"] in decision_ids:
            flag = row.get("answered_in_last_reply", False if row["suitable"] else None)
            if type(flag) is not bool or (flag and row["suitable"]):
                raise ValueError(
                    "invalid or missing answered_in_last_reply for the closing question"
                )
            if flag:
                answered.add(row["id"])
    return answered


def decisions(raw: str, choices: dict[str, str]) -> dict[str, bool]:
    return {key: value for key, (value, _) in assessments(raw, choices).items()}


def runtime() -> None:
    if find_spec("scenario") is None:
        raise ConfigError("adaptive dialogues require langwatch-scenario, a dependency of brao")


# Scenario can attach remote tracing to the host process. Only the priced model adapter
# runs in BRAO. A local subprocess owns Scenario and has no provider or tracing credentials.
_process: ContextVar[asyncio.subprocess.Process | None] = ContextVar("buyer_scenario", default=None)


@asynccontextmanager
async def local_session(enabled: bool) -> AsyncIterator[None]:
    if not enabled:
        yield
        return
    with TemporaryDirectory(prefix="brao-scenario-") as cache:
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
        env.update(
            SCENARIO_CACHE_DIR=cache,
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            SCENARIO_DISABLE_SIMULATION_REPORT_INFO="1",
            OTEL_SDK_DISABLED="true",
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            __name__,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        token = _process.set(process)
        try:
            yield
        finally:
            _process.reset(token)
            if process.stdin:
                process.stdin.close()
            if process.returncode is None:
                try:
                    await asyncio.wait_for(process.wait(), timeout=3)
                except TimeoutError:
                    process.kill()
                    await process.wait()


async def evaluate(
    history: list[dict[str, str]],
    choices: dict[str, str],
    invoke: Callable[[], Awaitable[Completion]],
) -> Completion:
    process = _process.get()
    if process is None or not process.stdin or not process.stdout:
        raise ConfigError("local Scenario session is unavailable")
    process.stdin.write((json.dumps([history, choices]) + "\n").encode())
    await process.stdin.drain()
    if await process.stdout.readline() != b"evaluate\n":
        raise ConfigError("local Scenario worker could not restore the buyer transcript")
    try:
        reply = await invoke()
    except BaseException:
        process.stdin.write(b"null\n")
        await process.stdin.drain()
        await process.stdout.readline()
        raise
    process.stdin.write((json.dumps(reply.text) + "\n").encode())
    await process.stdin.drain()
    if await process.stdout.readline() != b"ok\n":
        raise ValueError("Scenario rejected the selector response")
    return reply


def _worker() -> None:
    def local_only(event: str, args: tuple[Any, ...]) -> None:
        if event in ("socket.getaddrinfo", "socket.connect", "socket.sendto"):
            raise PermissionError("BRAO runs Scenario locally")

    sys.addaudithook(local_only)
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        scenario = import_module("scenario")

        async def run(history: list[dict[str, str]], choices: dict[str, str]) -> bool:
            valid = False

            async def choose(state: Any) -> None:
                nonlocal valid
                for message in history:
                    state.add_message(message.copy())
                visible = [{"role": m["role"], "content": m["content"]} for m in state.messages]
                if visible != history:
                    raise ValueError("inconsistent visible transcript")
                print("evaluate", file=output, flush=True)
                reply = json.loads(sys.stdin.readline())
                if isinstance(reply, str):
                    decisions(reply, choices)
                    valid = True

            outcome = await scenario.arun(
                name="Buyer continuation",
                description="Assess the next reviewed buyer messages",
                agents=[],
                verbose=False,
                fetch_remote_traces=False,
                script=[choose, scenario.succeed()],
            )
            return bool(outcome.success and valid)

        async def serve() -> None:
            for line in sys.stdin:
                history, choices = json.loads(line)
                try:
                    ok = await run(history, choices)
                except (TypeError, ValueError):
                    ok = False
                print("ok" if ok else "invalid", file=output, flush=True)

        asyncio.run(serve())


if __name__ == "__main__":
    _worker()
