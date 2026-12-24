"""AudioFC local checks, semantic judgment and Inspect scorer wiring."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from typing import Any, Literal

from inspect_ai.model import (
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    ResponseSchema,
    get_model,
)
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    NOANSWER,
    Score,
    Scorer,
    Target,
    accuracy,
    grouped,
    scorer,
)
from inspect_ai.solver import TaskState
from inspect_ai.util import JSONSchema
from inspect_evals_utils.code import strip_json_fence
from jsonschema import Draft202012Validator, FormatChecker

from .dataset import DATASET_REVISION, DATASET_VERSION, validate_candidate_count
from .prompts import JUDGE_PROMPT
from .utils import (
    _Prediction,
    _Schema,
    is_read,
    output_error,
    parse_datetime,
    public_tool_schema,
)

DEFAULT_JUDGE_MODEL = "openrouter/openai/gpt-5.4"
SCORER_VERSION = "semantic_v32"
MODES = ("limited", "continued")
JUDGE_SETTINGS: dict[str, Any] = {
    "reasoning_effort": "medium",
    "max_tokens": 4096,
}


class ScoringCase:
    """Working state for one saved prediction and one evaluation mode."""

    def __init__(
        self,
        row: dict[str, Any],
        prediction: dict[str, Any],
        *,
        mode: str,
        candidate_count: int,
    ) -> None:
        if mode not in {"limited", "continued"}:
            raise ValueError(f"Unsupported interaction mode: {mode}.")
        self.reference = row
        self.output = _Prediction.model_validate(prediction)
        self.interaction = self.output.generation_meta.get("interaction", {})
        self.sequential = row["task"] == "sequential_dependent_calls"
        self.track = (
            "sequential_completion"
            if self.sequential
            else "trajectory_entry_diagnostic"
            if len(row["expected_outputs"]) > 1
            else "static_decision"
        )
        self.target = row["expected_outputs"][-1 if self.sequential else 0]
        if mode == "limited" and self.interaction.get("events") and not self.sequential:
            self.output = _Prediction.model_validate(self.interaction["events"][0]["response"])
            self.interaction = {}
        turns = row["turns"]
        after_turn = row["expected_outputs"][0]["after_turn"]
        stop = next(i for i, t in enumerate(turns) if t["id"] == after_turn) + 1
        self.history = turns[:stop]
        self.expected_calls = self.target["expected_function_calls"]
        self.calls = [call.model_dump(exclude={"id"}) for call in self.output.calls]
        tools = {t["function"]["name"]: t for t in row["tools"]}
        self.offered_tools = [
            public_tool_schema(tools[name]) for name in row["tool_sets"][str(candidate_count)]
        ]
        self.tools = {t["function"]["name"]: t["function"] for t in self.offered_tools}
        self.reference_tools = {t["function"]["name"]: t["function"] for t in row["tools"]}
        self.observations: list[dict] = []


def calls_error(case: ScoringCase) -> str | None:
    """Check native JSON arguments against the tools the model was offered."""
    try:
        json.dumps(case.calls, allow_nan=False)
    except (TypeError, ValueError):
        return "Non-finite or invalid JSON arguments."
    for call in case.calls:
        if call["name"] not in case.tools:
            return "Tool was not offered: " + call["name"]
        validator = Draft202012Validator(
            case.tools[call["name"]]["parameters"], format_checker=FormatChecker()
        )
        if error := next(validator.iter_errors(call["arguments"]), None):
            return f"{call['name']}{error.json_path}: {error.message}"
        # Local date patterns also need calendar and daylight-saving validation.
        for name, field in case.reference_tools[call["name"]]["parameters"]["properties"].items():
            if field.get("x-audiofc-local-datetime") and name in call["arguments"]:
                try:
                    parse_datetime(
                        call["arguments"][name],
                        case.reference["context"]["user_timezone"],
                    )
                except ValueError as error:
                    return f"{call['name']}.{name}: {error}"
    return None


def call_set_error(case: ScoringCase) -> str | None:
    """Every authored action needs one submission; extra calls are errors."""
    expected = Counter(c["name"] for c in case.expected_calls)
    actual = Counter(c["name"] for c in case.calls)
    extra = _extra_calls(case)
    if expected - actual or extra:
        return f"Expected calls {[c['name'] for c in case.expected_calls]}; received {[c['name'] for c in case.calls]}."
    return None


def _extra_calls(case: ScoringCase) -> Counter[str]:
    extra = Counter(c["name"] for c in case.calls) - Counter(c["name"] for c in case.expected_calls)
    return Counter(
        {
            name: count
            for name, count in extra.items()
            if not case.sequential or not is_read(case.reference_tools[name])
        }
    )


def interaction_error(case: ScoringCase) -> tuple[str, str] | None:
    """Check the interaction boundary and ground dependent values in earlier results."""
    if not case.interaction:
        return (
            ("pending", "Sequential evaluation requires an interaction trace.")
            if case.sequential and not _extra_calls(case)
            else None
        )
    stop = case.interaction["stop_reason"]
    if stop == "call_limit":
        return "fail", "The interaction exceeded its tool-call budget."
    if _extra_calls(case):
        return "fail", "An extra or unexpected call was submitted."
    if case.sequential and (issue := _sequential_error(case)):
        return issue
    if stop in {"inference_error", "resolver_error"}:
        return "pending", case.interaction["error"] or stop
    return None


def _sequential_error(case: ScoringCase) -> tuple[str, str] | None:
    # Results become available only after their entire assistant response.
    initial = json.dumps(case.history) + json.dumps(case.reference["context"])
    for event in case.interaction["events"]:
        for call in event["response"]["calls"]:
            function = case.reference_tools[call["name"]]
            read = is_read(function)
            expected = next((c for c in case.expected_calls if c["name"] == call["name"]), {})
            fields = set(expected.get("result_arguments", []))
            if read:
                fields.update(
                    k
                    for k in call["arguments"]
                    if k in {"id", "ids"} or k.endswith(("_id", "_ids"))
                )
            for name in fields:
                schema = function["parameters"]["properties"][name]
                value = call["arguments"].get(name, schema.get("default"))
                if (
                    read
                    and name not in expected.get("result_arguments", [])
                    and (
                        ("default" in schema and value == schema["default"])
                        or _explicit(value, initial)
                    )
                ):
                    continue
                if not _observed(case, name, value, schema):
                    return (
                        "fail",
                        f"{call['name']}.{name} was not observed in prior results.",
                    )
            if (
                "start_at" in fields
                and function["x-audiofc"]["tool_id"] == "restaurant_reserve"
                and not _restaurant_slot(case, call)
            ):
                return (
                    "fail",
                    "No observed reservation slot fits this restaurant and party.",
                )
        case.observations.extend(event["results"])
    # Intermediate reads are evidence; only the requested final calls form the answer.
    names = {c["name"] for c in case.expected_calls}
    if case.interaction["stop_reason"] == "missing_mock_coverage" and any(
        c["name"] not in names for c in case.interaction["events"][-1]["response"]["calls"]
    ):
        return "pending", case.interaction["error"] or "Missing intermediate mock result."
    # An unavailable authored lookup can block a valid chain. Other unavailable
    # lookups may be recovered from; the normal final-call checks still apply.
    authored = {
        call["name"]
        for step in case.reference["expected_outputs"]
        for call in step["expected_function_calls"]
        if case.reference_tools[call["name"]]["x-audiofc"]["tool_id"]
        not in case.reference["mock_world"]
    }
    unavailable = {
        name for event in case.interaction["events"] for name in event.get("unavailable_tools", [])
    }
    missing = Counter(c["name"] for c in case.expected_calls) - Counter(
        c["name"] for c in case.calls
    )
    if unavailable & authored and missing:
        return "pending", "An authored lookup had no simulated response."
    case.calls = [
        c for c in case.calls if c["name"] in names or not is_read(case.reference_tools[c["name"]])
    ]
    return None


def _explicit(value: Any, text: str) -> bool:
    values = value if isinstance(value, list) else [value]
    return all(
        isinstance(item, str)
        and re.search(r"(?<![\w.-])" + re.escape(item) + r"(?![\w-]|\.\w)", text)
        for item in values
    )


def _observed(
    case: ScoringCase,
    name: str,
    value: Any,
    schema: dict,
    *,
    observations: list[dict] | None = None,
) -> bool:
    keys = {name, name.removesuffix("s") if name.endswith("_ids") else name}
    if name.endswith("_place_id"):
        keys.add("place_id")
    if name == "recipient":
        keys.add("phone")
    values = value if name.endswith("_ids") and isinstance(value, list) else [value]

    def contains(source: Any, target: Any) -> bool:
        if isinstance(source, dict):
            return any(
                (key in keys and equivalent(item, target)) or contains(item, target)
                for key, item in source.items()
            )
        return isinstance(source, list) and any(contains(item, target) for item in source)

    def equivalent(left: Any, right: Any) -> bool:
        if schema.get("format") == "date-time" or schema.get("x-audiofc-local-datetime"):
            if not isinstance(left, str) or not isinstance(right, str):
                return False
            try:
                timezone = case.reference["context"]["user_timezone"]
                return parse_datetime(left, timezone) == parse_datetime(right, timezone)
            except ValueError:
                return False
        if name == "recipient" and isinstance(left, str) and isinstance(right, str):
            return re.sub(r"[ ().-]", "", left) == re.sub(r"[ ().-]", "", right)
        return left == right

    return all(
        any(
            contains(entry["result"], item)
            for entry in (case.observations if observations is None else observations)
        )
        for item in values
    )


def _restaurant_slot(case: ScoringCase, call: dict) -> bool:
    args = call["arguments"]
    return any(
        entry["call"]["name"] == "restaurant_get_availability"
        and entry["call"]["arguments"]["place_id"] == args["place_id"]
        and entry["result"].get("place_id") == args["place_id"]
        and any(
            parse_datetime(slot["start_at"])
            == parse_datetime(args["start_at"], case.reference["context"]["user_timezone"])
            and slot["max_party_size"] >= args["party_size"]
            for slot in entry["result"]["slots"]
        )
        for entry in case.observations
    )


def match_calls(case: ScoringCase) -> list[list[int]]:
    """Pair calls by tool, backend IDs and numeric bounds; the judge checks intent."""
    known_ids = [_candidate_ids(case, call) for call in case.calls]
    return [
        [
            i
            for i, call in enumerate(case.calls)
            if call["name"] == expected["name"]
            and _ids_match(
                {**known_ids[i], **expected["arguments"]},
                call["arguments"],
                case.reference_tools[expected["name"]]["parameters"],
            )
            and all(
                numeric_accepted(rule, call["arguments"].get(field), call["arguments"])
                for field, rule in expected.get("numeric_acceptance", {}).items()
            )
        ]
        for expected in case.expected_calls
    ]


def _candidate_ids(case: ScoringCase, call: dict) -> dict:
    # Ground extra IDs only in context or results available before this call.
    observations = [{"result": case.reference["context"]}]
    for event in case.interaction.get("events", []):
        if any(
            c["name"] == call["name"] and c["arguments"] == call["arguments"]
            for c in event["response"]["calls"]
        ):
            break
        observations.extend(event["results"])
    user_text = "\n".join(t["content"] for t in case.history if t["role"] == "user")
    properties = case.reference_tools[call["name"]]["parameters"]["properties"]
    return {
        name: value
        for name, value in call["arguments"].items()
        if (name in {"id", "ids"} or name.endswith(("_id", "_ids")))
        and (
            _observed(case, name, value, properties.get(name, {}), observations=observations)
            # A user-mentioned value may be an ID or a display label. The judge
            # must resolve that ambiguity; occurrence alone does not make it valid.
            or _explicit(value, user_text)
        )
    }


def _ids_match(expected: dict, actual: dict, schema: dict) -> bool:
    # Defaults belong to this tool's own field, not a peer tool or a display name.
    for name, actual_value in actual.items():
        field = schema.get("properties", {}).get(name, {})
        value = expected.get(name, field.get("default"))
        if isinstance(actual_value, dict):
            if not _ids_match(value if isinstance(value, dict) else {}, actual_value, field):
                return False
        elif name in {"id", "ids"} or name.endswith(("_id", "_ids")):
            if name not in expected and "default" not in field:
                return False
            supplied = actual_value
            if (
                field.get("x-audiofc-unordered")
                and isinstance(value, list)
                and isinstance(supplied, list)
            ):
                value, supplied = [
                    sorted(v, key=lambda item: json.dumps(item, sort_keys=True))
                    for v in (value, supplied)
                ]
            if value != supplied:
                return False
    return True


def judge_input(case: ScoringCase, targets: Any) -> dict[str, Any]:
    """Give the judge the visible request, relevant tool contracts and prediction."""
    return {
        "task": case.reference["task"],
        "track": case.track,
        "initial_discovery": case.track == "trajectory_entry_diagnostic",
        "user_input_modes": ["audio" for t in case.history if t["role"] == "user"],
        "history": case.history,
        "context": case.reference["context"],
        "tools": [
            # Preserve the public contracts actually offered to the model, in
            # their offered order, without scoring-only annotations.
            public_tool_schema(tool["function"])
            for tool in case.offered_tools
        ],
        "targets": targets,
        "candidate_calls": case.calls,
        "candidate_response": (None if case.expected_calls else case.output.response_text),
        "tool_observations": case.observations,
        "evaluation_endpoint": (
            "The candidate answer appears once. Observations contain lookup results, "
            "including a final read's own result; this is not another submission. "
            "Code checks causal grounding. Recorded actions are not executed."
            " Standalone replies after acknowledgements only end call targets."
        ),
        "reference_number_sequences": number_sequences(case.history),
        "candidate_number_sequences": number_sequences(case.calls),
    }


def _number_texts(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _number_texts(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _number_texts(child)
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        yield str(value)


def number_sequences(value: Any) -> list[dict[str, Any]]:
    """Expose decoded digits and lengths; the judge still checks each requirement."""
    return [
        {"text": text, "digits": digits, "num_digits": len(digits)}
        for text in sorted(
            {
                match
                for leaf in _number_texts(value)
                for match in re.findall(r"(?<!\w)\+?\d[\d ().-]{6,}\d(?!\w)", leaf)
            }
        )
        if (digits := re.sub(r"\D", "", text))
    ]


def numeric_accepted(
    contract: dict[str, Any],
    value: Any,
    arguments: dict[str, Any],
) -> bool:
    """Check a requested increase/decrease against its starting value and range."""
    # Booleans are not numeric arguments, even though Python treats them as integers.
    if type(value) not in (int, float):
        return False
    value = Decimal(str(value))
    # Temperature targets may use a different unit from the reference.
    unit_field = contract.get("unit_argument")
    if unit_field:
        supplied_unit = arguments.get(unit_field)
        unit = (
            {"C": "C", "F": "F", "celsius": "C", "fahrenheit": "F"}.get(supplied_unit)
            if isinstance(supplied_unit, str)
            else None
        )
        if unit is None:
            return False
        if unit != contract["canonical_unit"]:
            value = (value - 32) * 5 / 9 if unit == "F" else value * 9 / 5 + 32
    # Apply direction, whole-number requirements and range/step constraints.
    baseline = Decimal(str(contract["state_value"]))
    if not (value > baseline if contract["direction"] == "increase" else value < baseline):
        return False
    bounds = contract["bounds"]
    if bounds["value_type"] == "integer" and value % 1:
        return False
    keywords = {
        "minimum": "minimum",
        "maximum": "maximum",
        "exclusive_minimum": "exclusiveMinimum",
        "exclusive_maximum": "exclusiveMaximum",
        "multiple_of": "multipleOf",
    }
    schema = {
        keywords[k]: Decimal(str(v)) for k, v in bounds.items() if k in keywords and v is not None
    }
    return Draft202012Validator(schema).is_valid(value)


def has_matching(edges: list[list[int]]) -> bool:
    """Give each expected call a different eligible prediction, in any order."""
    owners: dict[int, int] = {}

    def assign(gold: int, seen: set[int]) -> bool:
        for actual in edges[gold]:
            if actual in seen:
                continue
            seen.add(actual)
            if actual not in owners or assign(owners[actual], seen):
                owners[actual] = gold
                return True
        return False

    return all(assign(gold, set()) for gold in range(len(edges)))


class Judgment(_Schema):
    reason: str
    verdict: Literal["correct", "incorrect", "uncertain"]


def score_local(
    row: dict[str, Any],
    prediction: dict[str, Any],
    *,
    revision: str,
    mode: str = "limited",
    candidate_count: int = 20,
    version: str = "v1.0",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Check the prediction locally and prepare any remaining semantic judgment."""
    case = ScoringCase(
        row,
        prediction,
        mode=mode,
        candidate_count=candidate_count,
    )
    score: dict[str, Any] = {
        "status": "fail",
        "reason": "",
        "task": case.reference["task"],
        "domain": case.reference["domain"],
        "candidate_count": candidate_count,
        "interaction_mode": mode,
        "revision": revision,
        "version": version,
        "scorer_version": SCORER_VERSION,
    }

    def fail(reason: str) -> tuple[dict[str, Any], None]:
        return {**score, "reason": reason}, None

    # Reject generation errors, then validate the native predicted calls.
    if error := output_error(case.output.model_dump()) or calls_error(case):
        return fail(error)
    if issue := interaction_error(case):
        return {**score, "status": issue[0], "reason": issue[1]}, None
    if error := call_set_error(case):
        return fail(error)

    targets: Any
    if case.expected_calls:
        # Check objective facts here; the judge reviews meaning and wording.
        matches = match_calls(case)
        if not has_matching(matches):
            return fail("Calls do not match the required backend IDs or numeric bounds.")
        targets = [
            {**expected, "candidate_indices": candidates}
            for expected, candidates in zip(case.expected_calls, matches, strict=True)
        ]
    else:
        # Clarification, confirmation and unavailable tools need a text reply.
        if case.target["decision"] == "tool_call" or not (case.output.response_text or "").strip():
            return fail("A nonempty assistant text reply was required.")
        targets = {k: case.target.get(k, []) for k in ("required_information", "target_functions")}
        targets["decision"] = case.target["decision"]

    # The remaining question is whether the response satisfies the request.
    score.update(status="pending", reason="Semantic judgment required.")
    return score, judge_input(case, targets)


async def _score_judge(
    score_record: dict[str, Any],
    judge_input: dict[str, Any],
    *,
    model: Any,
    judge_requested_model: str,
    max_retries: int,
    timeout_seconds: int,
    attempt_timeout_seconds: int,
) -> dict[str, Any]:
    """Ask the configured judge for the remaining semantic decision."""
    provenance = {
        "judge_requested_model": judge_requested_model,
        "judge_prompt_sha256": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest(),
        "judge_settings": dict(JUDGE_SETTINGS),
    }
    response = await model.generate(
        input=[
            ChatMessageUser(content=json.dumps(judge_input, ensure_ascii=False)),
            # Keep grading rules after the case's quoted wording.
            ChatMessageSystem(content=JUDGE_PROMPT),
        ],
        config=GenerateConfig(
            reasoning_effort="medium",
            max_tokens=4096,
            response_schema=ResponseSchema(
                name="judgment",
                json_schema=JSONSchema.model_validate(Judgment.model_json_schema()),
                strict=True,
            ),
            max_retries=max_retries,
            timeout=timeout_seconds,
            attempt_timeout=attempt_timeout_seconds,
        ),
    )
    provenance["judge_model"] = response.model or judge_requested_model
    content = response.completion or ""
    try:
        judgment = Judgment.model_validate_json(strip_json_fence(content))
        if not judgment.reason.strip():
            return {**score_record, **provenance, "reason": "Empty judge reason."}
    except ValueError as error:
        # Keep an unusable judgment pending rather than turning it into a pass/fail.
        return {
            **score_record,
            **provenance,
            "reason": f"Invalid judgment: {type(error).__name__}.",
        }
    return {
        **score_record,
        **provenance,
        "status": {"correct": "pass", "incorrect": "fail", "uncertain": "pending"}[
            judgment.verdict
        ],
        "reason": judgment.reason,
    }


def _score_value(record: dict[str, Any]) -> str:
    status = record["status"]
    if status == "pass":
        return CORRECT
    if status == "fail":
        return INCORRECT
    return NOANSWER


def _answer_text(prediction: dict[str, Any]) -> str:
    if prediction.get("response_text"):
        return str(prediction["response_text"])
    return json.dumps(prediction.get("calls", []), ensure_ascii=False)


@scorer(metrics=[accuracy(), grouped(accuracy(), "task")])
def audiofc_scorer(
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    mode: Literal["limited", "continued"] = "limited",
    candidate_count: int = 20,
    revision: str = DATASET_REVISION,
    version: str = DATASET_VERSION,
    max_retries: int = 2,
    timeout: int = 600,
    attempt_timeout: int = 60,
) -> Scorer:
    """Score one AudioFC interaction locally, then with the semantic judge."""
    validate_candidate_count(candidate_count)
    if mode not in MODES:
        raise ValueError(f"Unsupported interaction mode: {mode}.")

    async def score(state: TaskState, target: Target) -> Score:
        del target
        row = state.metadata.get("row")
        raw_prediction = state.metadata.get("prediction")
        if not isinstance(row, dict) or not isinstance(raw_prediction, dict):
            raise ValueError("Sample metadata is missing the AudioFC row or prediction.")
        if raw_prediction.get("id", row["id"]) != row["id"]:
            raise ValueError("Prediction ID does not match the dataset row.")
        prediction = {k: v for k, v in raw_prediction.items() if k != "id"}
        result, payload = score_local(
            row,
            prediction,
            mode=mode,
            revision=revision,
            version=version,
            candidate_count=candidate_count,
        )
        if payload is not None:
            grader = get_model(judge_model, role="grader", default=DEFAULT_JUDGE_MODEL)
            result = await _score_judge(
                result,
                payload,
                model=grader,
                judge_requested_model=judge_model,
                max_retries=max_retries,
                timeout_seconds=timeout,
                attempt_timeout_seconds=attempt_timeout,
            )
        return Score(
            value=_score_value(result),
            explanation=result["reason"],
            answer=_answer_text(prediction),
            metadata=result,
        )

    return score
