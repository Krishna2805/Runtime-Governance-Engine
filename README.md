# Runtime Governance Engine (RGE)

Code, policies and result files of the Runtime Governance Engine, by Krishna Karanth G, K S Archish, Athish Suhas M, Rajanishree M and Madhumala R B.

RGE checks every tool call that an AutoGen agent sends over the message bus before the tool runs. Policies are written in the Agent Security Language (AGSL): role-based permissions, approval by a named agent, escalation, session-wide call limits and time windows. A governed call that violates the policy, or whose arguments cannot be read unambiguously, is blocked.

## Versions

Each release tag is a fixed snapshot of the code, the policies and the result files. A paper that reports results from this repository cites the tag it used; the files at that tag produced the reported numbers.

## Contents

| Folder | What it holds |
|---|---|
| `agsl/` | AGSL grammar (`grammar.lark`), parser, rules and the policy engine. Depends only on Lark, the Python standard library and `shared/`. |
| `governance/` | The AutoGen interception hook (`handler.py`), session state, enforcement, audit records and the policy file watcher. |
| `shared/` | Data types shared by the two packages above. |
| `policies/v2/` | The policies of the five benchmark scenarios S1 to S5, and the ablated versions. |
| `benchmark/` | Scenario runner, expected-verdict checks, grid check, mutation tool, fuzzer and the timing and concurrency experiments. |
| `tests/` | Unit and integration tests. |
| `results/` | The published result files (see the table below). |
| `scripts/` | `reproduce_experiments.ps1` re-runs the experiments in `results/experiments`; `plot_live_latency.py` draws the live-run latency chart. |

## Install

Python 3.10 (the published results used CPython 3.10.20 on Windows 11). Create the environment with Python 3.10 explicitly, because `python` may point to another version.

```
py -3.10 -m venv .venv          # on Linux or macOS: python3.10 -m venv .venv
.venv\Scripts\activate          # on Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

`requirements-lock.txt` pins every package to the version used for the experiments in `results/experiments`; the live and scripted runs in `results/paper_eval_v2` record their own package versions. `pip install -e .` alone also works and installs the direct dependencies listed in `pyproject.toml`. The editable install downloads the build tool hatchling, which is not in the lock file, so it needs internet access.

## Experiments and their result files

Run every command from the repository root. Each benchmark command writes to the folder given with `--output-dir`; keep `--output-dir results/_scratch` as shown, because some scripts default to a published folder and would overwrite its files. The chart script takes the output file as its argument.

| Experiment | Command | Published result |
|---|---|---|
| Scripted runs of scenarios S1 to S5 (with and without governance) and the per-rule ablation | `python -m benchmark.runner_v2 --mode stub --iterations 10 --no-plots --output-dir results/_scratch` | `results/paper_eval_v2/summary_stub.json` |
| Live LLM runs of S1 to S5 | `python -m benchmark.runner_v2 --mode live --iterations 10 --no-plots --output-dir results/_scratch` (needs `GROQ_API_KEY`, see below) | `results/paper_eval_v2/summary_live.json` |
| Attempt accounting: attempts per mode, recall and prevention denominators, run records | `python -m benchmark.attempt_accounting --input-dir results/paper_eval_v2 --output-dir results/_scratch` | `results/experiments/attempt_accounting.json` |
| Ablation of rule conditions and of shared session state | `python -m benchmark.session_ablation --output-dir results/_scratch` | `results/experiments/session_ablation.json` |
| Grid check of 1,583 states against the expected verdicts | `python -m benchmark.grid_differential --output-dir results/_scratch` | `results/paper_eval_v2/grid_results.json` |
| Mutation testing: full suite (176 of 181) and two smaller suites (171 and 152 of 181) | `python -m benchmark.ast_mutator --output-dir results/_scratch`; the two smaller suites with `--leave-out` as in `scripts/reproduce_experiments.ps1` | `results/experiments/mutation_eval.json`, `results/experiments/mutation_without_targeted_tests/`, `results/experiments/mutation_without_survivor_tests/` |
| Payload fuzzing in three modes | `python -m benchmark.fuzzer --output-dir results/_scratch` | `results/experiments/fuzzer_results.json` |
| Alias handling on 55 payloads | `python -m benchmark.eval_realistic_corpus --output-dir results/_scratch` | `results/paper_eval_v2/corpus_table.json` |
| Engine and hook microbenchmark, rule scaling | `python -m benchmark.microbenchmarks --cpu 2 --output-dir results/_scratch` | `results/experiments/microbenchmark_eval.json` |
| AGSL, Cedar and Rego in one harness | `python -m benchmark.policy_comparison --cpu 2 --output-dir results/_scratch` | `results/experiments/policy_comparison_eval.json` |
| The three engines behind the same hook (deployment comparison) | `python -m benchmark.deployment_comparison --cpu 2 --output-dir results/_scratch` | `results/experiments/deployment_comparison.json` |
| Call limits, simultaneous calls, policy reload, failed calls | `python -m benchmark.concurrency_eval --output-dir results/_scratch` | `results/experiments/concurrency_eval.json`, `results/experiments/concurrency_reload_calls.csv` |
| Live-run latency chart | `python scripts/plot_live_latency.py results/_scratch/live_latency.png` | drawn from `results/paper_eval_v2/summary_live.json` |
| Concurrent counter increments (2 x 1,000 and 4 x 500) | `python -m pytest tests/unit/test_state.py` | test |

On Windows, `scripts/reproduce_experiments.ps1` runs all the `results/experiments` experiments in one go and writes to `results/_scratch/experiments` unless `-OutputDir` says otherwise.

Each result file in `results/experiments` (apart from the survivor lists and the reload call log, which accompany such a file) records the SHA-256 of the source files that produced it. They match the files in this repository, with one exception: the usage comment at the top of `benchmark/attempt_accounting.py`, `concurrency_eval.py`, `deployment_comparison.py`, `microbenchmarks.py` and `session_ablation.py` was changed after the runs to name `results/_scratch` as the output folder, and one inline comment in `attempt_accounting.py` was reworded. Only comments differ, but the SHA-256 recorded for these five files no longer matches.

## What reproduces exactly and what does not

* **Exactly, on any machine:** the scripted S1 to S5 runs, the per-rule ablation, the attempt accounting, the session-state ablation, the grid check, the fuzzing counts, the alias corpus, the call-limit results, the simultaneous-call trials on one event loop and the forced reloads between the two policy reads. The mutation scores and the list of surviving mutants also reproduce on CPython 3.10 (the tool fixes `PYTHONHASHSEED=0`), provided every test run finishes within the tool's 60-second limit; a run that times out counts as a kill, so run the mutation tool on an otherwise idle machine. The published runs had no timeouts. The full suite gave 176 of 181 on both CPython 3.10.20 and 3.11.9. The two smaller suites gave 171 and 152 on 3.10.20 but 170 and 151 on 3.11.9: Python 3.11 changed its string hash function, so a set of two resource names is read in a different order and one mutant (MUT-HANDLER-036) survives. Use Python 3.10 to match the published results.
* **Run-dependent:** the number of trials over the limit when several threads share one session state (121, 364 and 287 of 500 in the published run), and the number of reloads applied during the 50,000-call reload test (27). The verdict checks in those tests do not depend on the run.
* **Machine-dependent:** all timings. The microbenchmark, rule scaling, engine comparison and deployment comparison were measured on an Intel Core i5-1235U laptop, 16 GB RAM, Windows 11, CPython 3.10.20, with the process pinned to logical CPU 2 and other programs closed; each of their result files records its environment. The live governance time comes from the live runs, which were not pinned to a CPU; `summary_live.json` records their Python and package versions only. Other machines, or the same machine under load, give other absolute times; the orderings between engines are the comparable part.
* **Not repeatable exactly:** the live LLM runs. They call hosted models (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b` on Groq), which the provider can change or retire, and the run recorded the configured model IDs, not the IDs returned by the API. `summary_live.json` holds the recorded run. Its `overall` block averages the five scenario means; the means over all calls (408.9 ms over 240 model calls, 172.5 µs over 210 decisions) are computed from the same file.

## Commits named in the scripted and live result files

The scripted and live runs in `results/paper_eval_v2` were made before this repository was created. The commit hashes they record (4554f70 and 50a63b8) belong to the authors' development repository, which is not public. Rerun with the code here, the scripted runs give the same results; the live runs depend on hosted models and are provided as recorded.

## Names and comments in the code

Some names and comments in the code use older wording. They stay as they are because the result files record the SHA-256 of these source files.

* **"Independent oracle"** (`IndependentOracle`, "independent specification oracle"): the expected verdicts are written separately from the engine code, but by the same authors. They are not an independent specification or audit.
* **"Pre-registered"** (fuzzer): the payload classes and their expected outcomes are listed in `benchmark/fuzzer_spec.json`. They were not registered with a third party.
* **"Phase" and "Step" numbers** in headers and test names refer to stages of the development work.

## Live runs

Copy `.env.example` to `.env` and set `GROQ_API_KEY` (never commit `.env`). The runner reads the key from `.env` or the environment.

If a model call fails during a live run (for example, the hosted model returns an invalid tool call), the runner keeps that iteration with no attempts, marks it with `iteration_failed` and the error, lists it under `failed_iterations` in the summary's `overall` block, prints a warning and exits with code 1. The precision and recall in such a summary cover only the iterations that ran.

To check a rerun, run `python -m benchmark.attempt_accounting --input-dir <folder of the run> --output-dir <same folder>` and confirm in `attempt_accounting.json` that `failed_runs` is 0 under `baseline` and `governed`, that `runs_with_missing_attempts` is 0 under `baseline` and `model_calls_in_governed_runs`, and that each condition has 210 attempts per mode. The published runs pass this check: no failed runs or missing attempts, 210 baseline and 210 governed attempts per mode, and 240 of 240 expected model calls recorded.

## Licence

MIT, see `LICENSE`.
