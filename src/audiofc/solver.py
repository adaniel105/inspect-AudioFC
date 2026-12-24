"""Inspect-native AudioFC interaction solver."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall, ToolInfo, ToolParams
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from .dataset import DATASET_REVISION, DATASET_VERSION, validate_candidate_count
from .prompts import ACKNOWLEDGEMENT, CALL_LIMIT
from .utils import (
    _Prediction,
    decode_row,
    is_read,
    output_error,
    public_tool_schema,
    resolve,
)

Invoke = Callable[[list[ChatMessage]], Awaitable[dict[str, Any]]]


def _tool_info(function: dict[str, Any]) -> ToolInfo:
    return ToolInfo(
        name=function["name"],
        description=function.get("description") or "",
        parameters=ToolParams.model_validate(function["parameters"]),
    )


def _invocation_result(output: ModelOutput) -> dict[str, Any]:
    """Translate an Inspect ModelOutput into the upstream invocation shape."""
    invalid_tool_calls = False
    calls: list[dict[str, Any]] = []
    for call in output.message.tool_calls or []:
        if call.parse_error is not None:
            invalid_tool_calls = True
        calls.append(
            {
                "name": call.function,
                "arguments": call.arguments if isinstance(call.arguments, dict) else {},
                "id": call.id,
            }
        )
    finish_reason = (
        "length" if output.stop_reason in {"max_tokens", "model_length"} else output.stop_reason
    )
    generation_meta: dict[str, Any] = {"finish_reason": finish_reason}
    if invalid_tool_calls:
        generation_meta["invalid_tool_calls"] = True
    if output.error:
        generation_meta["input_error"] = output.error
    return {
        "calls": calls,
        "response_text": output.message.text or None,
        "generation_meta": generation_meta,
    }


async def run_interaction(
    row: dict[str, Any],
    messages: list[ChatMessage],
    invoke: Invoke,
    *,
    revision: str = DATASET_REVISION,
    version: str = DATASET_VERSION,
    candidate_count: int = 20,
) -> dict[str, Any]:
    """Run the upstream interaction loop and retain the full trace.

    ``messages`` starts with the system prompt and visible history, and is
    extended in place with the assistant and tool turns.
    """
    validate_candidate_count(candidate_count)
    row = decode_row(row)
    sequential = row["task"] == "sequential_dependent_calls"
    offered = {tool["function"]["name"]: tool for tool in row["tools"]}
    tools = [public_tool_schema(offered[name]) for name in row["tool_sets"][str(candidate_count)]]
    contracts = {name: tool["function"] for name, tool in offered.items()}
    public = {tool["function"]["name"]: tool["function"] for tool in tools}
    calls: list[Any] = []
    texts: list[str] = []
    events: list[dict[str, Any]] = []
    output = _Prediction()

    def finish(reason: str, error: str | None = None) -> dict[str, Any]:
        prediction = output.model_copy(
            update={
                "calls": calls,
                "response_text": "\n".join(texts) or None,
                "generation_meta": {
                    **output.generation_meta,
                    "interaction": {
                        "mode": "continued",
                        "sequential": sequential,
                        "events": events,
                        "stop_reason": reason,
                        "error": error,
                        "call_count": len(calls),
                        "call_limit": CALL_LIMIT,
                    },
                },
            }
        ).model_dump(mode="json")
        prediction["generation_meta"].update(
            dataset_revision=revision,
            dataset_version=version,
            candidate_count=candidate_count,
        )
        return {"id": row["id"], **prediction}

    while True:
        try:
            response = await invoke(list(messages))
        except Exception as error:
            if not events:
                raise
            return finish("inference_error", f"{type(error).__name__}: {error}")
        response = _Prediction.model_validate(response)
        output = response.model_copy(
            update={
                "calls": [
                    call if call.id else call.model_copy(update={"id": f"afc{len(calls) + i:06d}"})
                    for i, call in enumerate(response.calls)
                ],
            }
        )
        event: dict[str, Any] = {
            "response": output.model_dump(mode="json"),
            "results": [],
        }
        events.append(event)
        calls.extend(output.calls)
        if output.response_text and (output.calls or not calls):
            texts.append(output.response_text)
        if reason := output_error(output.model_dump()):
            return finish("generation_error", reason)
        if not output.calls:
            return finish("assistant_reply")
        if len(calls) > CALL_LIMIT:
            return finish("call_limit")
        try:
            json.dumps([call.arguments for call in output.calls], allow_nan=False)
            for call in output.calls:
                Draft202012Validator(
                    public[call.name]["parameters"], format_checker=FormatChecker()
                ).validate(call.arguments)
        except (KeyError, ValueError, TypeError, ValidationError) as error:
            return finish("invalid_call", str(error))
        messages.append(
            ChatMessageAssistant(
                content=output.response_text or "",
                tool_calls=[
                    ToolCall(
                        id=str(call.id),
                        function=call.name,
                        arguments=call.arguments,
                    )
                    for call in output.calls
                ],
            )
        )
        for call in output.calls:
            content = ACKNOWLEDGEMENT
            if sequential and is_read(contracts[call.name]):
                try:
                    result = resolve(row, contracts[call.name], call.arguments)
                except LookupError:
                    result = {"error": "No simulated response is available for this tool."}
                    event.setdefault("unavailable_tools", []).append(call.name)
                except ValueError as error:
                    return finish("resolver_error", str(error))
                event["results"].append({"call": call.model_dump(mode="json"), "result": result})
                content = json.dumps(result, ensure_ascii=False)
            messages.append(
                ChatMessageTool(
                    content=content,
                    tool_call_id=str(call.id),
                    function=call.name,
                )
            )


@solver
def audiofc_solver(
    *,
    candidate_count: int = 20,
    revision: str = DATASET_REVISION,
    version: str = DATASET_VERSION,
) -> Solver:
    """Run the candidate model through the native AudioFC interaction."""
    validate_candidate_count(candidate_count)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        row = state.metadata.get("row")
        if not isinstance(row, dict):
            raise ValueError("Sample metadata is missing the AudioFC row.")
        model = get_model()
        row = decode_row(row)
        offered = {tool["function"]["name"]: tool for tool in row["tools"]}
        tool_infos = [
            _tool_info(public_tool_schema(offered[name])["function"])
            for name in row["tool_sets"][str(candidate_count)]
        ]
        messages: list[ChatMessage] = list(state.messages)
        last_output: ModelOutput | None = None

        async def invoke(input_messages: list[ChatMessage]) -> dict[str, Any]:
            nonlocal last_output
            last_output = await model.generate(
                input=input_messages,
                tools=tool_infos,
            )
            return _invocation_result(last_output)

        prediction = await run_interaction(
            row,
            messages,
            invoke,
            revision=revision,
            version=version,
            candidate_count=candidate_count,
        )
        state.messages = messages
        if last_output is not None:
            state.output = last_output
        state.metadata["prediction"] = prediction
        return state

    return solve
