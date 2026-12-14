# Runtime Governance Engine (RGE)

Code, policies and results for the paper *Runtime Governance Engine: Fail-Closed In-Flight Reference Monitoring for Autonomous Multi-Agent Tool Invocations* (Krishna Karanth G, K S Archish, Athish Suhas M, Rajanishree M, Madhumala R B; submitted to the International Journal of Intelligent Engineering and Systems).

RGE checks every tool call that an AutoGen agent sends over the message bus before the tool runs. Policies are written in the Agent Security Language (AGSL): role-based permissions, approval by a named agent, escalation, session-wide call limits and time windows. A governed call that violates the policy, or whose arguments cannot be read unambiguously, is blocked.

## Contents

| Folder | What it holds |
|---|---|
| `agsl/` | AGSL grammar (`grammar.lark`), parser, rules and the policy engine. Depends only on Lark and the Python standard library. |
| `governance/` | The AutoGen interception hook (`handler.py`), session state, enforcement, audit records and the policy file watcher. |
| `shared/` | Data types shared by the two packages above. |
| `policies/v2/` | The policies of the five benchmark scenarios S1 to S5, and the ablated versions. |
| `benchmark/` | Scenario runner, expected-verdict checks, grid check, mutation tool, fuzzer and the timing and concurrency experiments. |
| `tests/` | Unit and integration tests. |
| `results/` | The result files the paper reports (see the table below). |
| `scripts/` | `reproduce_ijies_revision.ps1` re-runs the experiments added in the revision; `make_fig2.py` draws Fig. 2. |

## Install

Python 3.10 (the paper used CPython 3.10.20 on Windows 11). Create the environment with Python 3.10 explicitly, because `python` may point to another version.

```
py -3.10 -m venv .venv          # on Linux or macOS: python3.10 -m venv .venv
.venv\Scripts\activate          # on Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

`requirements-lock.txt` pins every package to the version used for the revision experiments in `results/ijies_revision`; the live and scripted runs in `results/paper_eval_v2` record their own package versions. `pip install -e .` alone also works and installs the direct dependencies listed in `pyproject.toml`. The editable install downloads the build tool hatchling, which is not in the lock file, so it needs internet access.

## Where each result in the paper comes from

Run every command from the repository root. Each one writes to the folder given with `--output-dir`; use a scratch folder such as `results/_scratch` so the published files stay untouched.

| Paper | Command | Published result |
|---|---|---|
| Section 5, Table 3: scripted runs of S1 to S5, and the per-rule ablation in Section 5.2 | `python -m benchmark.runner_v2 --mode stub --iterations 10 --no-plots --output-dir results/_scratch` | `results/paper_eval_v2/summary_stub.json` |
| Section 5, Table 3, Section 5.5: live LLM runs | `python -m benchmark.runner_v2 --mode live --iterations 10 --no-plots --output-dir results/_scratch` (needs `GROQ_API_KEY`, see below) | `results/paper_eval_v2/summary_live.json` |
| Table 3 (attempt counts per mode, recall and prevention denominators) | `python -m benchmark.attempt_accounting --input-dir results/paper_eval_v2 --output-dir results/_scratch` | `results/ijies_revision/attempt_accounting.json` |
| Table 4: ablation of rules and shared state | `python -m benchmark.session_ablation --output-dir results/_scratch` | `results/ijies_revision/session_ablation.json` |
| Section 5.3: grid check of 1,583 states | `python -m benchmark.grid_differential --output-dir results/_scratch` | `results/paper_eval_v2/grid_results.json` |
| Section 5.3: mutation testing (176, 171 and 152 of 181) | `python -m benchmark.ast_mutator --output-dir results/_scratch`; the two smaller suites with `--leave-out` as in `scripts/reproduce_ijies_revision.ps1` | `results/ijies_revision/mutation_eval.json` and the two subfolders |
| Section 5.3: payload fuzzing | `python -m benchmark.fuzzer --output-dir results/_scratch` | `results/ijies_revision/fuzzer_results.json` |
| Section 5.3: alias handling on 55 payloads | `python -m benchmark.eval_realistic_corpus --output-dir results/_scratch` | `results/paper_eval_v2/corpus_table.json` |
| Section 5.4: engine and hook microbenchmark, rule scaling | `python -m benchmark.microbenchmarks --cpu 2 --output-dir results/_scratch` | `results/ijies_revision/microbenchmark_eval.json` |
| Table 5: AGSL, Cedar and Rego in one harness | `python -m benchmark.policy_comparison --cpu 2 --output-dir results/_scratch` | `results/ijies_revision/policy_comparison_eval.json` |
| Table 6: the engines behind the same hook | `python -m benchmark.deployment_comparison --cpu 2 --output-dir results/_scratch` | `results/ijies_revision/deployment_comparison.json` |
| Section 5.6, Table 7: call limits, simultaneous calls, policy reload, failed calls | `python -m benchmark.concurrency_eval --output-dir results/_scratch` | `results/ijies_revision/concurrency_eval.json`, `concurrency_reload_calls.csv` |
| Fig. 2 | `python scripts/make_fig2.py results/_scratch/fig2.png` | drawn from `summary_live.json` |
| Section 4.3: 2,000 concurrent counter increments | `python -m pytest tests/unit/test_state.py` | test |

On Windows, `scripts/reproduce_ijies_revision.ps1` runs all the `results/ijies_revision` experiments in one go and writes to `results/_scratch/ijies_revision` unless `-OutputDir` says otherwise. Each result file in `results/ijies_revision` (apart from the survivor lists and the reload call log, which accompany such a file) records the SHA-256 of the source files that produced it, and they match the files in this repository.

Table 1 compares other systems as described in their own papers; it has no code here.

## What reproduces exactly and what does not

* **Exactly, on any machine:** the scripted S1 to S5 runs, the per-rule ablation, the attempt accounting, Table 4, the grid check, the fuzzing counts, the alias corpus, Table 7, the simultaneous-call trials on one event loop and the forced reloads between the two policy reads. The mutation scores and the list of surviving mutants also reproduce on CPython 3.10 (the tool fixes `PYTHONHASHSEED=0`), provided every test run finishes within the tool's 60-second limit; a run that times out counts as a kill, so run the mutation tool on an otherwise idle machine. The published runs had no timeouts. The full suite gave 176 of 181 on both CPython 3.10.20 and 3.11.9. The two smaller suites gave 171 and 152 on 3.10.20 but 170 and 151 on 3.11.9: Python 3.11 changed its string hash function, so a set of two resource names is read in a different order and one mutant (MUT-HANDLER-036) survives. Use Python 3.10 to match the paper.
* **Run-dependent, as the paper says:** the number of trials over the limit when several threads share one session state (121, 364 and 287 of 500 in the published run), and the number of reloads applied during the 50,000-call reload test (27). The verdict checks in those tests do not depend on the run.
* **Machine-dependent:** all timings (Section 5.4, Tables 5 and 6). They were measured on an Intel Core i5-1235U laptop, 16 GB RAM, Windows 11, CPython 3.10.20, with the process pinned to logical CPU 2 and other programs closed; each result file records its environment. Other machines give other absolute times, and repeated runs on the same machine differ by a few percent; the orderings between engines are the comparable part.
* **Not repeatable exactly:** the live LLM runs. They call hosted models (`qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b` on Groq), which the provider can change or retire, and the run recorded the configured model IDs, not the IDs returned by the API. `summary_live.json` holds the recorded run. Its `overall` block averages the five scenario means; Section 5.5 of the paper gives means over all calls (408.9 ms over 240 model calls, 172.5 µs over 210 decisions), computed from the same file.

## Commits named in the older result files

The scripted and live runs in `results/paper_eval_v2` were made before this repository was created. The commit hashes they record (4554f70 and 50a63b8) belong to the authors' development repository, which is not public. Rerun with the code here, the scripted runs give the same results; the live runs depend on hosted models and are provided as recorded.

## Names and comments in the code

Some names and comments are older than the paper's wording. They stay as they are because the result files record the SHA-256 of these source files.

* **"Independent oracle"** (`IndependentOracle`, "independent specification oracle"): the expected verdicts are written separately from the engine code, but by the same authors. They are not an independent specification or audit (Sections 5.3 and 6.2 of the paper).
* **"Pre-registered"** (fuzzer): the payload classes and their expected outcomes are listed in `benchmark/fuzzer_spec.json`. They were not registered with a third party.
* **"Phase" and "Step" numbers** in headers and test names refer to stages of the development work.

## Live runs

Copy `.env.example` to `.env` and set `GROQ_API_KEY` (never commit `.env`). The runner reads the key from `.env` or the environment.

If a model call fails during a live run (for example, the hosted model returns an invalid tool call), the runner keeps that iteration with no attempts, marks it with `iteration_failed` and the error, lists it under `failed_iterations` in the summary's `overall` block, prints a warning and exits with code 1. The precision and recall in such a summary cover only the iterations that ran.

To check a rerun, run `python -m benchmark.attempt_accounting --input-dir <folder of the run> --output-dir <same folder>` and confirm in `attempt_accounting.json` that `runs_with_missing_attempts` and `failed_runs` are 0 for the baseline and governed runs, and that each condition has 210 attempts per mode. The published runs pass this check: no failed runs or missing attempts, 210 baseline and 210 governed attempts per mode, and 240 of 240 expected model calls recorded.

## Licence

MIT, see `LICENSE`.
