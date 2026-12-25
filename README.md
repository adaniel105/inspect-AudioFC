# AudioFC

A benchmark for evaluating function calling from speech using native audio.

<!-- Contributors: Automatically Generated -->

Contributed by [@adaniel105](https://github.com/adaniel105)
<!-- /Contributors: Automatically Generated -->

<!-- Usage: Automatically Generated -->

## Usage

First, install dependencies:

```bash
uv sync
```

Then run evaluations. AudioFC takes native audio input, so use an audio-capable (STT)
model and provide your openrouter/openai-compatible `API_KEY`. The usage examples predominantly use openrouter, but this can be swapped out accordingly. The semantic judge
defaults to `gpt-5.4`, as used in the original [evaluation](https://www.liquid.ai/blog/audio-fc-v1.0#results)

AudioFC's dataset tool schemas include optional fields, so disable Inspect's
`strict_tools` provider default for OpenRouter (`-M strict_tools=false`).
Without it, OpenAI audio models reject the request with
`invalid_function_parameters`:

```bash
export OPENROUTER_API_KEY=<openrouter-api-key>

uv run inspect eval audiofc/audiofc \
  --model openrouter/openai/gpt-audio-mini \
  -M strict_tools=false \
  --max-connections 4 --max-samples 4
```

The explicit `--max-connections` and `--max-samples` caps avoid Inspect's adaptive
concurrency ramping to ~100 while every sample carries audio and may also call
the judge.

You can also import tasks as Python objects:

```python
from inspect_ai import eval
from audiofc import audiofc

eval(
    audiofc(),
    model="openrouter/openai/gpt-audio-mini",
    model_args={"strict_tools": False},
)
```

After running evaluations, view logs with:

```bash
uv run inspect view
```

To avoid passing the model and key each time, create a git-ignored `.env` file:

```bash
INSPECT_EVAL_MODEL=openrouter/openai/gpt-audio-mini
INSPECT_EVAL_MODEL_ARGS=strict_tools=false
OPENROUTER_COMPATBILE_API_KEY=<openrouter-api-key>
```

<!-- /Usage: Automatically Generated -->

<!-- Options: Automatically Generated -->

## Options

You can control a variety of options from the command line. For example:

```bash
uv run inspect eval audiofc/audiofc --limit 10
uv run inspect eval audiofc/audiofc --max-connections 4 --max-samples 4
uv run inspect eval audiofc/audiofc -T candidate_count=5 -T mode=continued
uv run inspect eval audiofc/audiofc \
  -T judge_model=openrouter/openai/gpt-5.4 \
  --model openrouter/openai/gpt-audio-mini \
  -M strict_tools=false
```

See `uv run inspect eval --help` for all available options.
<!-- /Options: Automatically Generated -->

<!-- Parameters: Automatically Generated -->

## Parameters

### `audiofc`

- `judge_model` (str): Inspect model used for the semantic judge (OpenRouter by default, matching the upstream GPT-5.4 judge). (default: `'openrouter/openai/gpt-5.4'`)
- `mode` (Literal['limited', 'continued']): `limited` scores the first assistant response (the full interaction for sequential dependent calls); `continued` scores the full interaction. (default: `'limited'`)
- `candidate_count` (int): Number of candidate tools offered per scenario: one of 5, 10, 15, or 20. (default: `20`)
- `max_retries` (int): Retry limit for candidate and judge model calls. (default: `2`)
- `timeout` (int): Overall timeout in seconds for each model call. (default: `600`)
- `attempt_timeout` (int): Timeout in seconds for each individual request attempt. (default: `60`)
- `time_limit` (int): Sample wall-clock limit in seconds. (default: `900`)
- `working_limit` (int): Sample working-time limit in seconds. (default: `720`)

<!-- /Parameters: Automatically Generated -->

## Dataset

AudioFC v1.0 (`LiquidAI/audio-fc`, config `v1.0`, split `test`) has 1,000 English
scenarios across 8 task types and 6 domains. The test split is read from
[LiquidAI/audio-fc](https://huggingface.co/datasets/LiquidAI/audio-fc) at commit
[`960a918`](https://huggingface.co/datasets/LiquidAI/audio-fc/tree/960a9181620488a1770e61376643aef218ee9f41)
(`960a9181620488a1770e61376643aef218ee9f41`). `DATASET_REVISION` in
`src/audiofc/dataset.py` passes that revision to Hugging Face `load_dataset`;
the same revision keys the local cache and appears in task and sample metadata.
The dataset itself is not vendored in this repository.

Every scenario has preset candidate-tool sets of 5, 10, 15, and 20 tools.
The default `candidate_count=20` matches the leaderboard protocol. Each sample
keeps only the offered tools plus tools referenced by the reference output, and
removes scoring-only `x-audiofc*` metadata from the schemas sent to the model
and judge.

User turns are converted to `ContentAudio(..., format="wav")` messages built
from the dataset's native recordings. There is no transcript, Whisper, or
Parakeet fallback. Authored system and assistant turns remain text messages.
The initial system prompt carries the upstream context/submission/sequential
instructions and frozen conversation context; the visible history stops at the
first expected checkpoint, matching the upstream solver.

The first run downloads the pinned 329 MB parquet file once and writes compact
row metadata plus WAV files under the Inspect cache (`audiofc/<revision>` under
`INSPECT_EVALS_CACHE_PATH`). Later runs read the local cache and never decode
audio in memory. If the initial Hub download stalls, run with
`HF_HUB_DISABLE_XET=1` to force the direct HTTP download; the cache is
identical. Tests are offline by default; the real Hub download test is marked
`slow`, `dataset_download`, and `huggingface`.

## Scoring

Scoring follows the upstream `semantic_v32` protocol:

1. **Local checks** reject unusable generations, invalid/unoffered tool calls,
   schema violations, wrong call counts/names, missing backend IDs, and numeric
   bound failures. Sequential interactions also ground dependent values in
   earlier mocked tool results.
2. **Semantic judge** (`openrouter/openai/gpt-5.4` by default) receives the
   visible history, frozen context, public tool contracts, reference targets,
   candidate calls/reply, and tool observations. It returns structured JSON
   `{reason, verdict}` with `reasoning_effort="medium"` and `max_tokens=4096`.
   `mode="continued"` scores the full interaction.

Inspect score mapping:

| Upstream result                                    | Inspect score                | Meaning                                               |
| -------------------------------------------------- | ---------------------------- | ----------------------------------------------------- |
| Local failure or judge `incorrect`                 | `I` (`INCORRECT`)            | Failed                                                |
| Judge `correct`                                    | `C` (`CORRECT`)              | Passed                                                |
| Pending, judge `uncertain`, empty/invalid judgment | `N` (`NOANSWER`, accuracy 0) | Not scored as passed; provenance retained in metadata |

Metrics include overall `accuracy` and accuracy grouped by the 8 `task` values
via `grouped(accuracy(), "task")`. Judge provenance (`judge_model`,
`judge_requested_model`, `judge_prompt_sha256`, `judge_settings`) and the full
upstream-style result record are retained in score metadata.

## Results

Full test split (1,000 samples), task version 1-A, Inspect 0.3.297, default
`candidate_count=20`, `mode=limited`, GPT-5.4 judge, one run per model:

| Model                                | Accuracy | Stderr |
| ------------------------------------ | -------- | ------ |
| `openrouter/qwen/qwen3.8-omni-flash` | 0.880    | 0.010  |
| `openrouter/xiaomi/mimo-v2.6-pro`    | 0.776    | 0.013  |

Qwen3.8 Omni Flash leads MiMo V2.6 Pro on 7 of 8 task types and all 6 domains;
MiMo is higher only on `clarification_required` (0.950 vs 0.783). Both runs
completed all 1,000 samples.

The [evaluation report](src/audiofc/README.md#evaluation-report) has the outcome
breakdown, task and domain tables, efficiency metrics, failure analysis and the
commands.

## Deviations from the original implementation

| What changed                                                                                                                                     | Why                                                                                      | Expected effect on scores                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Runs as an Inspect task with native tool calls and `ContentAudio` input instead of the OpenAI-compatible reference runner.                       | Integrate with Inspect logs, media handling, metrics, and concurrency limits.            | None if the candidate model supports equivalent native audio/tool calling.  |
| Judge uses Inspect `Model.generate` with a structured response schema; fenced JSON is accepted via `strip_json_fence`.                           | Match Inspect model/provider configuration and tolerate provider formatting.             | Slightly fewer unusable judge replies; upstream rejects fenced JSON.        |
| Judge config uses `max_tokens=4096` (upstream uses `max_completion_tokens=4096`).                                                                | Inspect's `GenerateConfig` field for the same limit.                                     | Expected to be equivalent.                                                  |
| Per-sample metadata is compacted to offered/reference tools, visible history, and sequential-only mock worlds; rows and WAVs are cached locally. | Keep logs smaller and avoid repeated Hugging Face downloads or in-memory audio decoding. | None on scoring.                                                            |
| Model call and sample limits are explicit: `max_retries=2`, `timeout=600`, `attempt_timeout=60`, `time_limit=900`, `working_limit=720`.          | Bound slow audio/judge requests and keep Inspect progress reporting responsive.          | None on successful calls; failed/stalled calls time out instead of hanging. |
| Pending, uncertain, or invalid judgments map to Inspect `NOANSWER` instead of upstream's refusal to aggregate pending records.                   | Preserve the sample in Inspect logs and expose the failure mode in metrics/metadata.     | Counted as 0 accuracy rather than excluded from the denominator.            |

## Getting started

```bash
uv sync
uv run pre-commit install
export OPENROUTER_API_KEY=<openrouter-api-key>
uv run inspect eval audiofc/audiofc --model openrouter/openai/gpt-audio-mini -M strict_tools=false --limit 10 --max-connections 4 --max-samples 4
uv run inspect view
```

Put `INSPECT_EVAL_MODEL`, `INSPECT_EVAL_MODEL_ARGS=strict_tools=false`, and API
keys in `.env` (git-ignored) to avoid passing them each time. The dev
dependencies include the `anthropic` and `openai` SDKs; Inspect needs the
provider package for the candidate model you choose.

## Checks and tests

```bash
make check   # ruff, basedpyright, inspect-evals-lint, generated README sections, pre-commit
make test    # pytest
```

Slow/Hub tests run with `uv run pytest --runslow`; the dataset download test also
carries `dataset_download` and `huggingface` markers. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the other gates.

## Layout

```text
src/audiofc/
  audiofc.py       task wiring and request/sample limits
  dataset.py       pinned loader, WAV/row cache, Sample conversion
  prompts.py       upstream context/submission/sequential/judge prompts
  solver.py        Inspect-native interaction loop
  scorer.py        local scoring, judge call, Inspect metrics
  utils.py         schemas, lookup resolution, row decoding, output checks
tests/test_audiofc.py   offline tests + marked Hub download test
agent_artefacts/trajectory_analysis/inspect_scout/   Scout scanners
```

## Skills

The `inspect-evals` skills (create-eval, investigate-dataset, ensure-test-coverage, read-eval-logs, check-trajectories-workflow, eval-validity-review, eval-report-workflow) come from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills).

- Claude Code: open this folder and trust it. The plugin loads from `.claude/settings.json`; skills appear as `/inspect-evals:<name>`.
- Codex: `codex plugin marketplace add Generality-Labs/agent-skills` then `codex plugin add inspect-evals@generality`, once per machine.
- Other agents: `npx skills add Generality-Labs/agent-skills --agent <agent>`.

## Keeping up with the template

A weekly workflow runs `copier update` and opens a pull request when the template changed.
`README.md`, `src/audiofc/` and `tests/audiofc/` are never overwritten by an update.

## Citation
```bibtex
@article{liquidAI2026AudioFC,
  author = {Liquid AI},
  title = {AudioFC: Evaluating function calling from speech},
  journal = {Liquid AI Blog},
  year = {2026},
  note = {https://www.liquid.ai/blog/audio-fc-v1.0}
}
```

## License

MIT, Copyright (c) 2026 adaniel105. See [LICENSE](LICENSE).

This task builds on [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) and [inspect-evals-utils](https://github.com/Generality-Labs/inspect-evals-utils), both MIT licensed. Portions of the prompts and scoring behavior are adapted from Liquid AI's [AudioFC reference implementation](https://github.com/Liquid4All/audio-fc); additional licenses are included in [third-party-licenses/](third-party-licenses/). The AudioFC dataset is downloaded separately from [Hugging Face](https://huggingface.co/datasets/LiquidAI/audio-fc) and is not covered by this repository's MIT license.
