"""Offline tests for AudioFC dataset conversion, interaction and scoring."""

from __future__ import annotations

import hashlib
import importlib
import json
import wave
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import eval_async
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentAudio,
    ModelName,
)
from inspect_ai.scorer import CORRECT, INCORRECT, NOANSWER, Target
from inspect_ai.solver import TaskState

import audiofc.scorer as scorer_module
from audiofc.audiofc import EVAL_VERSION, build_audiofc_task
from audiofc.dataset import CANDIDATE_COUNTS, load_audiofc_dataset, record_to_sample
from audiofc.prompts import ACKNOWLEDGEMENT, JUDGE_PROMPT
from audiofc.scorer import audiofc_scorer, score_local
from audiofc.solver import audiofc_solver, run_interaction


def _write_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(b"\x00\x00\x00\x00")
    return path


def _tool(
    name: str,
    *,
    action: str = "create",
    tool_id: str | None = None,
    domain: str = "notes",
    object_name: str = "note",
    returns: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Perform {name}.",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string", "minLength": 1}},
                "required": ["note"],
                "additionalProperties": False,
            },
            "x-audiofc": {
                "tool_id": tool_id or name,
                "domain": domain,
                "action": action,
                "object": object_name,
                "returns": returns or {"type": "object", "properties": {}},
            },
        },
    }


def _row(
    audio_path: Path,
    *,
    task: str = "single_turn_single_call",
    decision: str = "tool_call",
    expected_calls: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    mock_world: dict[str, Any] | None = None,
) -> dict[str, Any]:
    calls = (
        expected_calls
        if expected_calls is not None
        else [{"name": "save_note", "arguments": {"note": "buy milk"}}]
    )
    row_tools = tools or [_tool("save_note"), _tool("distractor")]
    names = [tool["function"]["name"] for tool in row_tools]
    return {
        "id": "sample-1",
        "task": task,
        "domain": "notes",
        "context": {
            "reference_datetime": "2026-01-01T10:00:00",
            "user_timezone": "UTC",
            "locale": "en-US",
            "default_currency": "USD",
        },
        "turns": [{"id": "u1", "role": "user", "content": "Save buy milk."}],
        "tools": row_tools,
        "tool_sets": {"20": names, "5": names},
        "expected_outputs": [
            {
                "after_turn": "u1",
                "decision": decision,
                "expected_function_calls": calls,
                "assistant_response": "What should I save?" if decision == "clarify" else None,
                **(
                    {"required_information": ["note"], "target_functions": []}
                    if decision == "clarify"
                    else {}
                ),
            }
        ],
        "mock_world": mock_world or {},
        "user_audio_turn_ids": ["u1"],
        "user_audio_1": str(audio_path),
        "user_audio_2": None,
        "user_audio_3": None,
    }


def _prediction(
    calls: list[dict[str, Any]] | None = None,
    response_text: str | None = None,
    generation_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "calls": calls or [],
        "response_text": response_text,
        "generation_meta": generation_meta or {},
    }


def _sample_row(sample: Sample) -> dict[str, Any]:
    assert sample.metadata is not None
    row = sample.metadata["row"]
    assert isinstance(row, dict)
    return row


def _state(row: dict[str, Any], prediction: dict[str, Any]) -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id=row["id"],
        epoch=1,
        input="",
        messages=[],
        metadata={"row": row, "prediction": prediction},
    )


class _FakeJudgeOutput:
    def __init__(self, completion: str) -> None:
        self.completion = completion
        self.model = "fake/judge-model"


class _FakeJudge:
    def __init__(self, completions: list[str]) -> None:
        self._completions = completions
        self.calls: list[tuple[Any, Any]] = []

    async def generate(self, *, input: Any, config: Any) -> _FakeJudgeOutput:
        self.calls.append((input, config))
        return _FakeJudgeOutput(self._completions.pop(0))


def test_eval_version_and_candidate_counts() -> None:
    assert EVAL_VERSION == "1-A"
    assert CANDIDATE_COUNTS == (5, 10, 15, 20)
    with pytest.raises(ValueError, match="candidate_count"):
        record_to_sample({}, candidate_count=7)
    with pytest.raises(ValueError, match="candidate_count"):
        audiofc_solver(candidate_count=7)
    assert callable(audiofc_solver(candidate_count=5))


def test_task_wiring_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task_module = importlib.import_module("audiofc.audiofc")
    sample = record_to_sample(_row(_write_wav(tmp_path / "audio.wav")), candidate_count=5)
    monkeypatch.setattr(
        task_module,
        "load_audiofc_dataset",
        lambda *, candidate_count: MemoryDataset([sample], name=f"subset-{candidate_count}"),
    )
    task = task_module.audiofc(
        judge_model="openrouter/openai/gpt-5.4",
        mode="continued",
        candidate_count=5,
        max_retries=1,
        timeout=30,
        attempt_timeout=10,
        time_limit=60,
        working_limit=30,
    )
    assert task.time_limit == 60
    assert task.working_limit == 30
    assert task.config.max_retries == 1
    assert task.config.timeout == 30
    assert task.config.attempt_timeout == 10
    assert task.metadata["dataset_revision"] == "960a9181620488a1770e61376643aef218ee9f41"
    assert task.metadata["score_mode"] == "continued"
    assert task.metadata["candidate_count"] == 5


def test_record_to_sample_uses_native_audio_and_compacts_metadata(tmp_path: Path) -> None:
    audio_path = _write_wav(tmp_path / "audio.wav")
    record = _row(audio_path)
    sample = record_to_sample(record, candidate_count=5)

    assert sample.id == "sample-1"
    assert isinstance(sample.input, list)
    assert sample.input[0].role == "system"
    assert "Frozen conversation context:" in str(sample.input[0].content)
    user = sample.input[1]
    assert isinstance(user, ChatMessageUser)
    assert isinstance(user.content, list)
    assert len(user.content) == 1
    assert isinstance(user.content[0], ContentAudio)
    assert user.content[0].format == "wav"
    assert user.content[0].audio == str(audio_path.resolve())
    assert "transcript" not in json.dumps(sample.model_dump(mode="json")).lower()

    compact = _sample_row(sample)
    assert compact["mock_world"] == {}
    assert set(compact["tool_sets"]) == {"5"}
    assert {tool["function"]["name"] for tool in compact["tools"]} == {
        "save_note",
        "distractor",
    }


def test_record_to_sample_rejects_missing_audio(tmp_path: Path) -> None:
    record = _row(tmp_path / "missing.wav")
    with pytest.raises(ValueError, match="Missing native audio"):
        record_to_sample(record)


def test_record_to_sample_keeps_mock_world_for_sequential(tmp_path: Path) -> None:
    audio_path = _write_wav(tmp_path / "audio.wav")
    record = _row(
        audio_path,
        task="sequential_dependent_calls",
        mock_world={"save_note": [{"id": "n1"}]},
    )
    sample = record_to_sample(record)
    assert _sample_row(sample)["mock_world"] == {"save_note": [{"id": "n1"}]}


@pytest.mark.asyncio
async def test_run_interaction_records_tool_call_and_acknowledgement(tmp_path: Path) -> None:
    row = _row(_write_wav(tmp_path / "audio.wav"))
    compact = _sample_row(record_to_sample(row, candidate_count=20))
    messages: list[Any] = [ChatMessageUser(content="hello")]
    responses = [
        {
            "calls": [{"name": "save_note", "arguments": {"note": "buy milk"}}],
            "response_text": None,
            "generation_meta": {},
        },
        {"calls": [], "response_text": "Finished.", "generation_meta": {}},
    ]

    async def invoke(input_messages: list[Any]) -> dict[str, Any]:
        assert input_messages
        return responses.pop(0)

    prediction = await run_interaction(compact, messages, invoke, candidate_count=20)

    assert prediction["id"] == "sample-1"
    assert prediction["calls"][0]["name"] == "save_note"
    assert prediction["calls"][0]["id"] == "afc000000"
    assert prediction["generation_meta"]["interaction"]["stop_reason"] == "assistant_reply"
    assert len(prediction["generation_meta"]["interaction"]["events"]) == 2
    assert any(
        isinstance(message, ChatMessageAssistant) and message.tool_calls for message in messages
    )
    tool_messages = [message for message in messages if isinstance(message, ChatMessageTool)]
    assert [message.content for message in tool_messages] == [ACKNOWLEDGEMENT]


@pytest.mark.asyncio
async def test_run_interaction_resolves_sequential_reads(tmp_path: Path) -> None:
    audio_path = _write_wav(tmp_path / "audio.wav")
    search = _tool(
        "note_search",
        action="search",
        tool_id="note_search",
        object_name="note",
        returns={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"id": {"type": "string"}}},
                }
            },
        },
    )
    row = _row(
        audio_path,
        task="sequential_dependent_calls",
        expected_calls=[{"name": "save_note", "arguments": {"note": "milk"}}],
        tools=[search, _tool("save_note")],
        mock_world={"note_search": [{"id": "n1", "title": "milk"}]},
    )
    # The search tool takes a query rather than the note field.
    search["function"]["parameters"] = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    }
    compact = _sample_row(record_to_sample(row, candidate_count=20))
    messages: list[Any] = [ChatMessageUser(content="hello")]
    responses = [
        {
            "calls": [{"name": "note_search", "arguments": {"query": "milk"}}],
            "response_text": None,
            "generation_meta": {},
        },
        {"calls": [], "response_text": "Done.", "generation_meta": {}},
    ]

    async def invoke(input_messages: list[Any]) -> dict[str, Any]:
        return responses.pop(0)

    prediction = await run_interaction(compact, messages, invoke, candidate_count=20)
    events = prediction["generation_meta"]["interaction"]["events"]
    assert events[0]["results"][0]["result"] == {"items": [{"id": "n1"}]}
    tool_message = next(message for message in messages if isinstance(message, ChatMessageTool))
    assert isinstance(tool_message.content, str)
    assert json.loads(tool_message.content) == {"items": [{"id": "n1"}]}


def test_score_local_fails_when_expected_call_is_missing(tmp_path: Path) -> None:
    row = _sample_row(record_to_sample(_row(_write_wav(tmp_path / "audio.wav"))))
    result, payload = score_local(
        row,
        _prediction(response_text="I cannot help."),
        mode="limited",
        revision="rev",
    )
    assert result["status"] == "fail"
    assert "Expected calls" in result["reason"]
    assert payload is None


def test_score_local_prepares_judge_payload(tmp_path: Path) -> None:
    row = _sample_row(record_to_sample(_row(_write_wav(tmp_path / "audio.wav"))))
    prediction = _prediction(
        calls=[{"name": "save_note", "arguments": {"note": "buy milk"}, "id": "afc000000"}]
    )
    result, payload = score_local(row, prediction, mode="limited", revision="rev")
    assert result["status"] == "pending"
    assert payload is not None
    assert payload["task"] == "single_turn_single_call"
    assert payload["user_input_modes"] == ["audio"]
    assert payload["candidate_calls"][0]["name"] == "save_note"
    assert payload["tools"][0]["name"] == "save_note"
    assert "x-audiofc" not in json.dumps(payload["tools"])


@pytest.mark.asyncio
async def test_scorer_calls_judge_and_records_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    row = _sample_row(record_to_sample(_row(_write_wav(tmp_path / "audio.wav"))))
    prediction = _prediction(
        calls=[{"name": "save_note", "arguments": {"note": "buy milk"}, "id": "afc000000"}]
    )
    fake = _FakeJudge([json.dumps({"reason": "The call saves the note.", "verdict": "correct"})])
    monkeypatch.setattr(scorer_module, "get_model", lambda *args, **kwargs: fake)

    scorer = audiofc_scorer(judge_model="fake/judge-model", mode="limited")
    score = await scorer(_state(row, prediction), Target(""))
    assert score is not None
    assert score.metadata is not None
    assert score.value == CORRECT
    assert score.explanation == "The call saves the note."
    assert score.metadata["judge_requested_model"] == "fake/judge-model"
    assert score.metadata["judge_model"] == "fake/judge-model"
    assert (
        score.metadata["judge_prompt_sha256"] == hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()
    )
    assert score.metadata["judge_settings"] == {"reasoning_effort": "medium", "max_tokens": 4096}

    messages, config = fake.calls[0]
    assert isinstance(messages[0], ChatMessageUser)
    assert isinstance(messages[1], ChatMessageSystem)
    assert messages[1].content == JUDGE_PROMPT
    assert json.loads(messages[0].content)["candidate_calls"][0]["name"] == "save_note"
    assert config.max_tokens == 4096
    assert config.reasoning_effort == "medium"
    assert config.response_schema is not None
    assert config.response_schema.name == "judgment"
    assert config.response_schema.strict is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (json.dumps({"reason": "Wrong note.", "verdict": "incorrect"}), INCORRECT),
        (json.dumps({"reason": "Unclear.", "verdict": "uncertain"}), NOANSWER),
        ("not json", NOANSWER),
        (json.dumps({"reason": "  ", "verdict": "correct"}), NOANSWER),
    ],
)
async def test_scorer_judge_status_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    completion: str,
    expected: str,
) -> None:
    row = _sample_row(record_to_sample(_row(_write_wav(tmp_path / "audio.wav"))))
    prediction = _prediction(
        calls=[{"name": "save_note", "arguments": {"note": "buy milk"}, "id": "afc000000"}]
    )
    fake = _FakeJudge([completion])
    monkeypatch.setattr(scorer_module, "get_model", lambda *args, **kwargs: fake)
    scorer = audiofc_scorer(judge_model="fake/judge-model", mode="limited")
    score = await scorer(_state(row, prediction), Target(""))
    assert score is not None
    assert score.metadata is not None
    assert score.value == expected
    assert score.metadata["judge_prompt_sha256"]


@pytest.mark.asyncio
async def test_scorer_uses_response_schema_and_strip_fenced_judgment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    row = _sample_row(record_to_sample(_row(_write_wav(tmp_path / "audio.wav"))))
    prediction = _prediction(
        calls=[{"name": "save_note", "arguments": {"note": "buy milk"}, "id": "afc000000"}]
    )
    fenced = "```json\n" + json.dumps({"reason": "Matches.", "verdict": "correct"}) + "\n```"
    fake = _FakeJudge([fenced])
    monkeypatch.setattr(scorer_module, "get_model", lambda *args, **kwargs: fake)
    score = await audiofc_scorer(judge_model="fake/judge-model")(
        _state(row, prediction), Target("")
    )
    assert score is not None
    assert score.value == CORRECT


@pytest.mark.asyncio
async def test_scorer_skips_judge_on_local_failure(tmp_path: Path) -> None:
    row = _sample_row(record_to_sample(_row(_write_wav(tmp_path / "audio.wav"))))
    scorer = audiofc_scorer(judge_model="does/not/matter", mode="limited")
    score = await scorer(_state(row, _prediction(response_text="No call.")), Target(""))
    assert score is not None
    assert score.metadata is not None
    assert score.value == INCORRECT
    assert "judge_prompt_sha256" not in score.metadata


@pytest.mark.asyncio
async def test_eval_end_to_end_with_mock_model(tmp_path: Path) -> None:
    row = _row(_write_wav(tmp_path / "audio.wav"))
    sample = record_to_sample(row, candidate_count=20)
    task = build_audiofc_task(MemoryDataset([sample]), judge_model="mockllm/model")
    logs = await eval_async(
        tasks=task,
        model="mockllm/model",
        log_dir=str(tmp_path),
    )
    assert len(logs) == 1
    assert logs[0].status == "success"
    assert logs[0].samples
    scores = logs[0].samples[0].scores
    assert scores is not None
    assert scores["audiofc_scorer"].value == INCORRECT


@pytest.mark.slow
@pytest.mark.dataset_download
@pytest.mark.huggingface
def test_dataset_download_and_native_audio() -> None:
    dataset = load_audiofc_dataset(candidate_count=5)
    assert len(dataset) == 1000
    first = dataset[0]
    assert isinstance(first.input, list)
    assert any(
        isinstance(message, ChatMessageUser)
        and isinstance(message.content, list)
        and any(isinstance(part, ContentAudio) for part in message.content)
        for message in first.input
    )
