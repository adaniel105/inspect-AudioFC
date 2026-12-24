"""AudioFC: function calling from native speech with deterministic and judge scoring."""

from __future__ import annotations

from typing import Literal

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset
from inspect_ai.model import GenerateConfig
from inspect_evals_utils.metadata import load_eval_version

from .dataset import (
    DATASET_REVISION,
    DATASET_VERSION,
    load_audiofc_dataset,
    validate_candidate_count,
)
from .scorer import DEFAULT_JUDGE_MODEL, MODES, audiofc_scorer
from .solver import audiofc_solver

# The version comes from eval.yaml, the file beside this module.
EVAL_VERSION = load_eval_version(__file__)


def build_audiofc_task(
    dataset: Dataset,
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    mode: Literal["limited", "continued"] = "limited",
    candidate_count: int = 20,
    max_retries: int = 2,
    timeout: int = 600,
    attempt_timeout: int = 60,
    time_limit: int = 900,
    working_limit: int = 720,
) -> Task:
    """Create an AudioFC task around an already loaded dataset."""
    validate_candidate_count(candidate_count)
    if mode not in MODES:
        raise ValueError(f"Unsupported interaction mode: {mode}.")
    return Task(
        dataset=dataset,
        solver=audiofc_solver(
            candidate_count=candidate_count,
            revision=DATASET_REVISION,
            version=DATASET_VERSION,
        ),
        scorer=audiofc_scorer(
            judge_model=judge_model,
            mode=mode,
            candidate_count=candidate_count,
            revision=DATASET_REVISION,
            version=DATASET_VERSION,
            max_retries=max_retries,
            timeout=timeout,
            attempt_timeout=attempt_timeout,
        ),
        config=GenerateConfig(
            max_retries=max_retries,
            timeout=timeout,
            attempt_timeout=attempt_timeout,
        ),
        time_limit=time_limit,
        working_limit=working_limit,
        version=EVAL_VERSION,
        metadata={
            "dataset": "LiquidAI/audio-fc",
            "dataset_config": "v1.0",
            "dataset_revision": DATASET_REVISION,
            "dataset_version": DATASET_VERSION,
            "candidate_count": candidate_count,
            "score_mode": mode,
            "judge_model": judge_model,
        },
    )


@task
def audiofc(
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    mode: Literal["limited", "continued"] = "limited",
    candidate_count: int = 20,
    max_retries: int = 2,
    timeout: int = 600,
    attempt_timeout: int = 60,
    time_limit: int = 900,
    working_limit: int = 720,
) -> Task:
    """Evaluate native-audio function calling on AudioFC v1.0.

    Args:
        judge_model: Inspect model used for the semantic judge (OpenRouter by
            default, matching the upstream GPT-5.4 judge).
        mode: ``limited`` scores the first assistant response (the full
            interaction for sequential dependent calls); ``continued`` scores
            the full interaction.
        candidate_count: Number of candidate tools offered per scenario: one of
            5, 10, 15, or 20.
        max_retries: Retry limit for candidate and judge model calls.
        timeout: Overall timeout in seconds for each model call.
        attempt_timeout: Timeout in seconds for each individual request attempt.
        time_limit: Sample wall-clock limit in seconds.
        working_limit: Sample working-time limit in seconds.

    Returns:
        An Inspect task for AudioFC with deterministic local checks and an
        OpenRouter GPT-5.4 semantic judge.
    """
    return build_audiofc_task(
        load_audiofc_dataset(candidate_count=candidate_count),
        judge_model=judge_model,
        mode=mode,
        candidate_count=candidate_count,
        max_retries=max_retries,
        timeout=timeout,
        attempt_timeout=attempt_timeout,
        time_limit=time_limit,
        working_limit=working_limit,
    )
