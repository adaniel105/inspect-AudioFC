# AudioFC

Evaluation report for the AudioFC function-calling-from-speech task. Task setup, dataset, and scoring are documented in the [root README](../../README.md).

## Evaluation Report

Full test split, **1,000 of 1,000 samples** in each log, run on 22 and 23 December 2026 with task version `1-A`, Inspect `0.3.297`, `audiofc` `0.1.0`, dataset revision `960a9181620488a1770e61376643aef218ee9f41`, `candidate_count=20`, `mode="limited"`, and semantic judge `openrouter/openai/gpt-5.4`. Both runs completed with status `success` and no sample errors. Each model was run once.

| Model                                | Accuracy | Stderr | Time    |
| ------------------------------------ | -------- | ------ | ------- |
| `openrouter/qwen/qwen3.8-omni-flash` | 0.880    | 0.010  | 34m 27s |
| `openrouter/xiaomi/mimo-v2.6-pro`    | 0.776    | 0.013  | 84m 20s |

Accuracy is the Inspect `accuracy` metric on the 1,000-sample split. Stderr is the binomial standard error `sqrt(p(1-p)/n)`.

### Outcomes

`C` is correct, `I` is incorrect, and `N` is pending/invalid judgment, which maps to Inspect `NOANSWER` and counts as 0 in accuracy. Percentages are of the 1,000 samples.

| Model              | Judge invoked | Correct `C` | Local failure `I` | Judge failure `I` | Invalid judgment `N` | Timezone resolver `N` |
| ------------------ | ------------: | ----------: | ----------------: | ----------------: | -------------------: | --------------------: |
| Qwen3.8 Omni Flash |           951 | 880 (88.0%) |         45 (4.5%) |         55 (5.5%) |            16 (1.6%) |              4 (0.4%) |
| MiMo V2.6 Pro      |           882 | 776 (77.6%) |       115 (11.5%) |         97 (9.7%) |             9 (0.9%) |              3 (0.3%) |

### Accuracy by task type

Samples are shown once beneath the header because both models ran the same split. The last row is Qwen minus MiMo in percentage points.

| Model              | `clarification_required` | `confirmation_required` | `multi_turn_parallel_calls` | `multi_turn_single_call` | `no_applicable_tool` | `sequential_dependent_calls` | `single_turn_parallel_calls` | `single_turn_single_call` |
| ------------------ | -----------------------: | ----------------------: | --------------------------: | -----------------------: | -------------------: | ---------------------------: | ---------------------------: | ------------------------: |
| Samples            |                       60 |                      40 |                         101 |                      199 |                   40 |                          100 |                          140 |                       320 |
| Qwen3.8 Omni Flash |                    0.783 |                   0.750 |                       0.901 |                    0.869 |                0.950 |                        0.860 |                        0.864 |                     0.919 |
| MiMo V2.6 Pro      |                    0.950 |                   0.625 |                       0.733 |                    0.764 |                0.900 |                        0.830 |                        0.671 |                     0.797 |
| Difference (pp)    |                    -16.7 |                   +12.5 |                       +16.8 |                    +10.6 |                 +5.0 |                         +3.0 |                        +19.3 |                     +12.2 |

### Accuracy by domain

| Model              | `automotive` | `calendar_communication` | `commerce` | `files_media_utilities` | `smart_home` | `travel_local` |
| ------------------ | -----------: | -----------------------: | ---------: | ----------------------: | -----------: | -------------: |
| Samples            |          200 |                      150 |        150 |                     150 |          150 |            200 |
| Qwen3.8 Omni Flash |        0.920 |                    0.813 |      0.867 |                   0.900 |        0.960 |          0.825 |
| MiMo V2.6 Pro      |        0.885 |                    0.607 |      0.707 |                   0.773 |        0.860 |          0.785 |
| Difference (pp)    |         +3.5 |                    +20.7 |      +16.0 |                   +12.7 |        +10.0 |           +4.0 |

### Efficiency and operational metrics

| Model              | Run time | Mean / median sample | Max sample | Recovered retries | Sample errors | Judge calls | Call-budget stops | Invalid-call stops | Resolver-error stops |
| ------------------ | -------: | -------------------: | ---------: | ----------------: | ------------: | ----------: | ----------------: | -----------------: | -------------------: |
| Qwen3.8 Omni Flash |  34m 27s |      20.6 s / 18.1 s |    236.6 s |                 3 |             0 |         951 |                 0 |                  8 |                    4 |
| MiMo V2.6 Pro      |  84m 20s |      19.9 s / 15.8 s |    204.5 s |                 0 |             0 |         882 |                 1 |                  4 |                    4 |

Mean / median working time was 19.7 s / 18.0 s for Qwen3.8 Omni Flash and 18.4 s / 15.7 s for MiMo V2.6 Pro.

| Model              | Candidate input | Candidate output | Candidate reasoning | Judge input | Judge output | Judge reasoning |
| ------------------ | --------------: | ---------------: | ------------------: | ----------: | -----------: | --------------: |
| Qwen3.8 Omni Flash |       4,890,375 |          388,774 |             214,750 |   4,150,706 |      262,028 |         212,056 |
| MiMo V2.6 Pro      |       3,660,108 |          403,629 |             273,672 |   3,810,836 |      231,575 |         186,043 |

Candidate cache-read tokens were 2,770,432 for Qwen3.8 Omni Flash and 3,181,376 for MiMo V2.6 Pro; judge cache-read tokens were 19,712 and 0. Logged total tokens were 8,049,581 candidate and 4,432,446 judge for Qwen3.8 Omni Flash, and 7,245,113 candidate and 4,042,411 judge for MiMo V2.6 Pro.

### Local-check failures

The first five columns are mutually exclusive subsets of call-set mismatch; they sum to 32 failures for Qwen3.8 Omni Flash and 106 for MiMo V2.6 Pro.

| Model              | Total local failures | Unexpected call on no-call checkpoint | No required call returned | Extra or duplicate calls | Wrong/mixed call selection | Partial required-call set | Schema validation | Backend ID/bound mismatch | Sequential grounding, budget, or interaction |
| ------------------ | -------------------: | ------------------------------------: | ------------------------: | -----------------------: | -------------------------: | ------------------------: | ----------------: | ------------------------: | -------------------------------------------: |
| Qwen3.8 Omni Flash |                   45 |                                    18 |                         5 |                        5 |                          4 |                         0 |                 8 |                         3 |                                            2 |
| MiMo V2.6 Pro      |                  115 |                                    11 |                        49 |                       16 |                         24 |                         6 |                 4 |                         2 |                                            3 |

### Semantic judge failures

One primary pattern is assigned from each judge explanation. The totals equal the judge-failure `I` counts above.

| Model              | Total judge failures | Argument value/entity/action mismatch | Omitted or broadened constraint/detail | Unsupported, fabricated, or placeholder content | No-call reply issue |
| ------------------ | -------------------: | ------------------------------------: | -------------------------------------: | ----------------------------------------------: | ------------------: |
| Qwen3.8 Omni Flash |                   55 |                                    32 |                                      5 |                                              15 |                   3 |
| MiMo V2.6 Pro      |                   97 |                                    71 |                                     19 |                                               3 |                   4 |

### Observations from the logs

- **The headline gap is broad rather than concentrated in one subgroup.** Qwen3.8 Omni Flash scores higher on 7 of 8 task types and all 6 domains. The largest Qwen leads are `single_turn_parallel_calls` (+19.3 pp), `multi_turn_parallel_calls` (+16.8 pp), `confirmation_required` (+12.5 pp), and `single_turn_single_call` (+12.2 pp); the largest domain leads are `calendar_communication` (+20.7 pp), `commerce` (+16.0 pp), and `files_media_utilities` (+12.7 pp). MiMo V2.6 Pro's only task win is `clarification_required` (`0.950` vs `0.783`), where Qwen3.8 Omni Flash's local failures are all premature tool calls.

- **`confirmation_required` mixes two checkpoint types.** Of its 40 samples, 17 expect a confirmation reply and no tool call, while 23 expect a tool call. Both models are much weaker on the confirmation subset: Qwen3.8 Omni Flash passes 9/17 confirmation replies and 21/23 tool-call checkpoints; MiMo V2.6 Pro passes 7/17 and 18/23. MiMo V2.6 Pro's three semantic judge failures on confirmation replies include two of its non-English replies.

- **The models' local failures have opposite shapes.** Qwen3.8 Omni Flash's 45 local failures include 18 unexpected calls on no-call checkpoints (9 in `clarification_required`, 8 in `confirmation_required`, 1 in `no_applicable_tool`), 14 other call-set mismatches (5 returned no required call, 5 added extra or duplicate calls, and 4 chose a wrong/mixed set), and 8 schema violations. The remaining 5 are 3 backend ID/bound mismatches and 2 sequential/interaction failures. MiMo V2.6 Pro's 115 local failures include 49 samples returning no call when calls are required, 6 partial required-call sets, 24 wrong/mixed selections, 16 extra or duplicate calls, 11 unexpected calls on no-call checkpoints, 4 schema violations, 2 backend ID/bound mismatches, and 3 sequential/budget failures. Twenty of MiMo V2.6 Pro's 49 empty call sets are part of the non-English cluster below. All four MiMo V2.6 Pro schema failures are the same pattern, `home_routine_create.trigger.time` using `HH:MM:SS` where the schema requires `HH:MM`; Qwen3.8 Omni Flash's eight schema failures span several schemas.

- **Most pending outcomes are systematic rather than model uncertainty.** The 25 invalid-judgment `N` outcomes (16 Qwen3.8 Omni Flash, 9 MiMo V2.6 Pro) all contain valid JSON with a non-empty `reason` and a semantic verdict under another key (`result`, `correctness`, `judgment`, or `decision`) instead of the required `verdict`; the scorer raises `Invalid judgment: ValidationError.` and counts `N` as 0. Their stated semantic verdicts are 12 correct / 4 incorrect for Qwen3.8 Omni Flash and 6 correct / 3 incorrect for MiMo V2.6 Pro. If those stated verdicts were accepted as-is rather than rejected for schema drift, accuracy would be 0.892 and 0.782 respectively; the official scores above keep `N` at 0. Separately, 7 sequential dependent-call samples (4 Qwen3.8 Omni Flash, 3 MiMo V2.6 Pro) are pending with `A date-time filter requires a timezone.` The context supplies `user_timezone="America/New_York"`, but the sequential mock-result resolver raises on timezone-naive read filters. MiMo V2.6 Pro's `afc-824` passed after supplying `-04:00`; Qwen3.8 Omni Flash's `afc-230` failed locally for omitting the offset on `start_at`.

- **Semantic judge failures are overwhelmingly tool-action failures and strict grounding checks, not missing tools.** Judge failures occur on tool-call checkpoints in 52/55 Qwen3.8 Omni Flash cases and 93/97 MiMo V2.6 Pro cases. The judge enforces literal preservation: on Qwen3.8 Omni Flash, `afc-80` failed after normalizing phone `415-555-0198` to `+14155550198`, and `afc-329` failed for an unresolved `[Your name]` placeholder. `afc-16` broadened a cart lookup from an Aeron chair to query `"chair"`, while `afc-391` added the unsupported announcement `"Dinner is almost ready"`. On MiMo V2.6 Pro, `afc-37` grouped by day instead of room, `afc-883` omitted the required `fuel_type` filter, and `afc-978` invented the exact date `2026-09-28` for "yesterday". Omitted or broadened constraints are much more prominent for MiMo V2.6 Pro (19 primary cases vs 5 for Qwen3.8 Omni Flash); Qwen3.8 Omni Flash has more failures centered on fabricated or placeholder content in free-text fields (15 vs 3).

- **MiMo V2.6 Pro has a distinct non-English failure cluster.** All 22 observed non-English candidate replies are scored `I`: 2 German, 6 Danish, 2 Swedish, 9 Dutch, 2 Norwegian, and 1 Afrikaans. They fall entirely in single-turn or confirmation tasks (11 `single_turn_single_call`, 8 `single_turn_parallel_calls`, 3 `confirmation_required`), not in multi-turn or sequential tasks. They account for 20 of its 49 "no required call returned" local failures and 2 judge failures, and for 22 of its 212 incorrect outcomes (10.4%; 2.2% of all samples). Examples: `afc-8` (German) responds about flights to Frankfurt to an English request for a rental car under Daniel Kim; `afc-992` (German) writes an email signature for Fritz Müller instead of the requested Samira Khan; `afc-818` (Dutch) says the audio request is unclear rather than confirming an auto-reply setup. Qwen3.8 Omni Flash produced no non-English reply.

- **Wall-clock time was governed by concurrency, not slower per-sample responses.** Mean/median sample times were nearly identical (20.6/18.1 s vs 19.9/15.8 s), but MiMo V2.6 Pro's run took 84m 20s versus 34m 27s. The ratio of summed sample time to wall time is about 10.0 for Qwen3.8 Omni Flash (no `--max-connections` override logged) and about 3.9 for MiMo V2.6 Pro (capped at `--max-connections 4`). Qwen3.8 Omni Flash used more candidate input tokens (4.89M vs 3.66M) while MiMo V2.6 Pro used more candidate reasoning tokens (274k vs 215k). Qwen3.8 Omni Flash's judge token totals are 9–14% higher across input/output/reasoning, largely because it reached the judge on 951 samples versus 882.

### Commands

The non-default options recorded in the logs are shown below; all other task options used their defaults (`judge_model=openrouter/openai/gpt-5.4`, `mode=limited`, `candidate_count=20`, `max_retries=2`, `timeout=600`, `attempt_timeout=60`, `working_limit=720`).

```bash
export OPENROUTER_API_KEY=<openrouter-api-key>

# Qwen3.8 Omni Flash: task defaults, including time_limit=900
uv run inspect eval audiofc/audiofc \
  --model openrouter/qwen/qwen3.8-omni-flash

# MiMo V2.6 Pro: logged non-defaults
uv run inspect eval audiofc/audiofc \
  --model openrouter/xiaomi/mimo-v2.6-pro \
  --max-connections 4 \
  --time-limit 1800
```

- `--max-connections 4` changes throughput, not per-sample scoring, and is the main reason for the longer MiMo V2.6 Pro wall time.
- `--time-limit 1800` raises the per-sample wall-clock limit from the 900 s default; no sample reached either limit. Both runs used the 720 s working-time limit.

### Limitations

- Each model was run once, so repeat-run variability is not measured; the reported stderr is sampling error for the 1,000-sample split, not a confidence interval around a repeated-run mean.
- Semantic correctness comes from a single GPT-5.4 judge without human audit. Its strict literal matching rejects some benign-looking normalizations (for example, adding a country code to a phone number), and 25 judge replies used a different JSON verdict key and were conservatively counted as `N` (0 accuracy).
- `N` outcomes are scored as 0, including the 7 sequential timezone resolver cases. This preserves the samples in the denominator but understates their semantic pass rate.
- In `mode="limited"`, non-sequential samples are scored only on their first assistant response; later-turn interaction errors do not affect the score (as with MiMo V2.6 Pro `afc-506`). Sequential dependent-call samples are scored on the full interaction.
- Audio input has no transcript fallback; the non-English MiMo V2.6 Pro cluster reflects model behavior on the English dataset, but the audio itself was not separately audited.

## Citation

If you use AudioFC, please cite the AudioFC v1.0 release:

Liquid AI, "AudioFC: Evaluating function calling from speech", Liquid AI Blog, December 2026. <https://www.liquid.ai/blog/audio-fc-v1.0>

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

MIT, Copyright (c) 2026 adaniel105. See [LICENSE](../../LICENSE).

This task builds on [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) and [inspect-evals-utils](https://github.com/Generality-Labs/inspect-evals-utils), both MIT licensed. Portions of the prompts and scoring behavior are adapted from Liquid AI's [AudioFC reference implementation](https://github.com/Liquid4All/audio-fc); additional licenses are included in [third-party-licenses/](../../third-party-licenses/). The AudioFC dataset is downloaded separately from [Hugging Face](https://huggingface.co/datasets/LiquidAI/audio-fc) and is not covered by this repository's MIT license.
