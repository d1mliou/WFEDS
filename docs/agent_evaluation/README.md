# LLM agent evaluation: test suite, criteria and results

This folder holds the record-level results of the LLM agent evaluation. The test suite,
the evaluation criteria and the response schema are in `scripts/validation/`.

## Where each item is

| Item | File |
|---|---|
| Test suite (53 cases, requests in Greek with expected parameters and expected tool decision) | `scripts/validation/agent_eval_cases.jsonl` |
| Subset used in the comparison of response formats (33 cases) | `scripts/validation/agent_eval_cases_stagec33.jsonl` |
| Stage A and Stage B scoring (deterministic) | `scripts/validation/agent_eval.py` |
| Stage C criteria | `scripts/validation/stage_c_v3_rubric.md` |
| Stage C judge prompt and output schema | `scripts/validation/stage_c_v3_judge_prompt.txt`, `scripts/validation/stage_c_v3_judge_schema.json` |
| Structured response schema | `scripts/validation/wfeds_final_answer_schema.json` |
| Results, Stages A and B on the full suite | `stage_ab_53_cases.csv` |
| Results, comparison of response formats | `response_format_33_cases.csv` |

## Results files

Each row is one repetition of one test case by one model. Every case was repeated five times.

`stage_ab_53_cases.csv` (530 rows: 53 cases, 5 repetitions, 2 models)

- `model`: `gpt-5.6-luna` or `gpt-5.6-terra`
- `case_id`, `category`: as in the test suite
- `repetition`: 1 to 5
- `stage_a_pass`: the extracted scenario parameters match the reference parameters
- `stage_b_pass`: the tool was invoked when required and exactly once, or not invoked when it should not be

`response_format_33_cases.csv` (660 rows: 33 cases, 5 repetitions, 2 models, 2 response formats)

- `response_format`: `free` or `structured`
- `stage_a_pass`, `stage_b_pass`: as above
- `stage_c_state`: `PASS`, `FAIL`, or `NOT_REACHED` when the repetition produced no assessable final response (`stage_c_not_reached_reason`)
- `stage_c_pass`: all Stage C criteria satisfied
- `has_contradicted_information`, `has_unsupported_information`, `critical_events_complete`, `required_disclosures_complete`, `advice_grounded_and_caveated`, `limitations_complete`: the individual Stage C criteria
- `overall_pass`: Stages A, B and C all passed
- `failed_stages`: the stages that were not passed

Stages A and B are scored deterministically. The Stage C values are the final assessments of the author: an LLM judge first examined each response against the criteria, and the author then reviewed every judgment against the original response and the tool output.
