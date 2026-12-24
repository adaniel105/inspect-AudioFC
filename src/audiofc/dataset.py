"""AudioFC dataset loading, local audio cache and Inspect sample conversion."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    ContentAudio,
)
from inspect_evals_utils.cache import INSPECT_EVALS_CACHE_PATH

from .prompts import CONTEXT_PROMPT, SEQUENTIAL_PROMPT, SUBMISSION_PROMPT
from .utils import decode_row

DATASET_NAME = "LiquidAI/audio-fc"
DATASET_CONFIG = "v1.0"
DATASET_SPLIT = "test"
DATASET_REVISION = "960a9181620488a1770e61376643aef218ee9f41"
DATASET_VERSION = "v1.0"
DATASET_SIZE = 1000

CANDIDATE_COUNTS = (5, 10, 15, 20)
AUDIO_COLUMNS = ("user_audio_1", "user_audio_2", "user_audio_3")
_CACHE_DIR = INSPECT_EVALS_CACHE_PATH / "audiofc" / DATASET_REVISION
_ROWS_CACHE = _CACHE_DIR / "rows.jsonl"
_AUDIO_CACHE_DIR = _CACHE_DIR / "audio"

# Tests can replace these module-level paths without touching the user cache.
CACHE_DIR = _CACHE_DIR
ROWS_CACHE = _ROWS_CACHE
AUDIO_CACHE_DIR = _AUDIO_CACHE_DIR


def validate_candidate_count(candidate_count: int) -> int:
    if candidate_count not in CANDIDATE_COUNTS:
        raise ValueError(
            f"candidate_count must be one of {CANDIDATE_COUNTS}, got {candidate_count!r}."
        )
    return candidate_count


def _audio_bytes(value: Any) -> bytes | None:
    if isinstance(value, bytes | bytearray | memoryview):
        return bytes(value)
    if isinstance(value, Mapping):
        data = value.get("bytes")
        if data is not None:
            return bytes(data)
        path = value.get("path")
        if path:
            candidate = Path(path).expanduser()
            if candidate.exists():
                return candidate.read_bytes()
    if isinstance(value, str) and not value.startswith("data:"):
        path = Path(value).expanduser()
        if path.exists():
            return path.read_bytes()
    return None


def _store_audio(value: Any, sample_id: str, column: str, directory: Path) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value.startswith("data:"):
        return value
    if isinstance(value, str):
        path = Path(value).expanduser()
        if path.exists():
            return str(path.resolve())
    if isinstance(value, Mapping) and value.get("bytes") is None and value.get("path"):
        path = Path(value["path"]).expanduser()
        if path.exists():
            return str(path.resolve())
    data = _audio_bytes(value)
    if data is None:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"{sample_id}:{column}".encode()).hexdigest()[:24]
    path = directory / f"{digest}.wav"
    if not path.exists():
        temporary = path.with_suffix(f".wav.{os.getpid()}.tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
    return str(path)


def _download_rows() -> list[dict[str, Any]]:
    # Lazy imports keep record_to_sample and the offline tests fast. Non-streaming
    # loading plus cast_column(decode=False) avoids datasets' multiprocess
    # streaming shutdown crash while never decoding audio in memory.
    from datasets import Audio
    from inspect_evals_utils.huggingface import load_dataset

    dataset = load_dataset(
        DATASET_NAME,
        name=DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
    )
    for column in AUDIO_COLUMNS:
        if column in dataset.column_names:
            dataset = dataset.cast_column(column, Audio(decode=False))

    rows: list[dict[str, Any]] = []
    for raw in dataset:
        row = decode_row(cast(dict[str, Any], raw))
        for column in AUDIO_COLUMNS:
            if column in row:
                row[column] = _store_audio(row[column], str(row["id"]), column, AUDIO_CACHE_DIR)
        rows.append(row)
    return rows


def _write_rows_cache(rows: list[dict[str, Any]]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = ROWS_CACHE.with_name(f"{ROWS_CACHE.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(ROWS_CACHE)


def _read_rows_cache() -> list[dict[str, Any]] | None:
    if not ROWS_CACHE.exists():
        return None
    try:
        with ROWS_CACHE.open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source if line.strip()]
    except (OSError, ValueError):
        return None
    if len(rows) != DATASET_SIZE:
        return None
    return rows


def load_rows() -> list[dict[str, Any]]:
    """Load the pinned dataset, or the compact local cache created from it."""
    cached = _read_rows_cache()
    if cached is not None:
        return cached
    rows = _download_rows()
    if len(rows) != DATASET_SIZE:
        raise ValueError(f"Expected {DATASET_SIZE} AudioFC scenarios, loaded {len(rows)}.")
    _write_rows_cache(rows)
    return rows


def _audio_reference(value: Any, sample_id: str, column: str) -> str:
    path = _store_audio(value, sample_id, column, AUDIO_CACHE_DIR)
    if not path:
        raise ValueError(
            f"Missing native audio for {sample_id}.{column}; AudioFC does not use "
            "transcript fallbacks."
        )
    return path


def record_to_sample(
    record: dict[str, Any],
    *,
    candidate_count: int = 20,
) -> Sample:
    """Convert one decoded AudioFC row into an Inspect sample."""
    validate_candidate_count(candidate_count)
    row = decode_row(record)
    row_id = str(row["id"])
    sequential = row["task"] == "sequential_dependent_calls"

    system = CONTEXT_PROMPT + SUBMISSION_PROMPT
    if sequential:
        system += SEQUENTIAL_PROMPT
    system += "Frozen conversation context: " + json.dumps(row["context"], ensure_ascii=False)

    audio_columns = {
        turn_id: f"user_audio_{index + 1}"
        for index, turn_id in enumerate(row["user_audio_turn_ids"])
    }
    after_turn = row["expected_outputs"][0]["after_turn"]
    try:
        checkpoint = next(i for i, turn in enumerate(row["turns"]) if turn["id"] == after_turn)
    except StopIteration as error:
        raise ValueError(f"Checkpoint turn {after_turn!r} not found for {row_id}.") from error
    history_turns = row["turns"][: checkpoint + 1]

    messages: list[ChatMessage] = [ChatMessageSystem(content=system)]
    for turn in history_turns:
        role = turn["role"]
        if role == "user":
            turn_id = turn["id"]
            column = audio_columns.get(turn_id)
            if column is None or column not in row:
                raise ValueError(
                    f"No native audio column mapped for user turn {turn_id!r} of {row_id}."
                )
            path = _audio_reference(row[column], row_id, column)
            messages.append(ChatMessageUser(content=[ContentAudio(audio=path, format="wav")]))
        elif role == "system":
            messages.append(ChatMessageSystem(content=turn["content"]))
        elif role == "assistant":
            messages.append(ChatMessageAssistant(content=turn["content"]))
        else:
            raise ValueError(f"Unsupported turn role {role!r} in {row_id}.")

    offered_names = row["tool_sets"][str(candidate_count)]
    expected_names = {
        call["name"]
        for step in row["expected_outputs"]
        for call in step.get("expected_function_calls", [])
    }
    tools_by_name = {tool["function"]["name"]: tool for tool in row["tools"]}
    keep_names = list(dict.fromkeys([*offered_names, *sorted(expected_names)]))
    missing = [name for name in keep_names if name not in tools_by_name]
    if missing:
        raise ValueError(f"Missing tool schemas for {row_id}: {missing}.")

    compact_row = {
        "id": row_id,
        "task": row["task"],
        "domain": row["domain"],
        "context": row["context"],
        "turns": history_turns,
        "tools": [tools_by_name[name] for name in keep_names],
        "tool_sets": {str(candidate_count): list(offered_names)},
        "expected_outputs": row["expected_outputs"],
        "mock_world": row["mock_world"] if sequential else {},
    }
    target_step = compact_row["expected_outputs"][-1 if sequential else 0]
    target = json.dumps(target_step, ensure_ascii=False, sort_keys=True)
    return Sample(
        id=row_id,
        input=messages,
        target=target,
        metadata={
            "task": row["task"],
            "domain": row["domain"],
            "candidate_count": candidate_count,
            "dataset_revision": DATASET_REVISION,
            "dataset_version": DATASET_VERSION,
            "row": compact_row,
        },
    )


def load_audiofc_dataset(*, candidate_count: int = 20) -> Dataset:
    """Load all AudioFC scenarios as an Inspect dataset."""
    validate_candidate_count(candidate_count)
    samples = [record_to_sample(row, candidate_count=candidate_count) for row in load_rows()]
    return MemoryDataset(samples=samples, name=DATASET_NAME)
