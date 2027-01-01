# datasets/ — BabyCoder data

This whole folder is **regenerable** and not versioned (except this README). Exact figures for
the current version are in `v1/manifest.json` and `v1/report.md`, produced on every build.

## Layout

```
datasets/
├── external/                 # 1. raw sources downloaded as-is (HF), never modified
│   ├── <owner>__<name>/
│   └── sources_manifest.json #    revision, license, usage, contamination, sha256 of every file
├── interim/v1/               # 2. intermediate pipeline caches (disposable)
│   ├── problems.jsonl        #    imported problems, within BabyPython scope, reference validated
│   ├── import_stats.json     #    counts per source + rejection reasons
│   ├── analysis.jsonl        #    level, mutants, mask, "predict" program, mutation score
│   └── *.log
└── v1/                       # 3. FINAL DATASETS, single format, ready for training
    ├── cpt/train.jsonl        # Phase 1 — continued pretraining (raw text)
    ├── sft/train.jsonl        # Phase 2 — supervised fine-tuning (instruction -> response)
    ├── rl/train.jsonl         # Phase 3 — RL with executable reward (prompt + tests, NO response)
    ├── benchmark/
    │   ├── validation.jsonl  # checkpoint / hyperparameter selection, may be consulted freely
    │   └── test.jsonl        # final score ONLY — never inspect or iterate on it
    ├── internal/rl_reference.jsonl  # reference solutions for RL tasks (debugging/analysis, not training)
    ├── manifest.json         # sha256, row counts, distributions, unmet quotas
    └── report.md             # human-readable audit report (tables + examples)
```

**One phase = one file.** Evaluation is split in two: `validation` (to choose) and `test` (to
measure, locked). They are disjoint from each other and from every training file (by problem,
by function family, by code structure).

## Commands

```bash
python -m data.sources                                   # (re)download external/
python -m data.generate --config configs/data_v1.yaml --seed 42 --output datasets/v1 [--force]
python -m data.validate --input datasets/v1              # must end with "OK" (exit code 0)
python -m data.audit    --input datasets/v1              # regenerates report.md
```

`--force` redoes import and analysis; otherwise the `interim/` caches are reused.
The build is deterministic for a given seed.

## Pipeline stages (`data/generate.py`)

1. **Import** — one importer per source (`data/importers.py`) extracts code, instruction and tests
   (asserts / `check()`), then:
   - canonicalization (`ast.unparse`, no docstrings or annotations);
   - BabyPython V1 scope filter (`data/scope.py`, catalog `data/catalog/babypython_v1.yaml`):
     no import, class, try, lambda, generator…, whitelisted builtins and methods;
   - execution of the reference (`data/executor.py`, subprocess + timeout): it must pass its
     original tests;
   - expected outputs are recomputed and re-run under 3 other hash seeds: a test whose output
     depends on `set` ordering is dropped.
2. **Dedup + clusters** — same code structure (identifiers renamed) or same normalized
   instruction = duplicate. Related problems (same function name, same instruction) form a
   cluster that never spans two splits.
3. **Analysis** — level 1–8 (max over concepts; 7 = composition; 8 = comprehensions / recursion,
   outside the core), mutants (operators, comparisons, constants, `not`, `and/or`) → mutation
   score, masked line for `complete_code`, program + stdout for `predict_output`.
4. **Split** — test and validation first, sharing eligible clusters in proportion to their
   quotas; then RL (≤ 25 % of the remaining clusters per level); then train. The benchmark only
   accepts problems with ≥ 5 tests and a 100 % mutation score.
5. **Export** — varied instruction templates, single JSONL format (schema below).

## Row format (`data/schemas/babycoder_v1.schema.json`)

Fields shared by every row:

| field | meaning |
|---|---|
| `id` | `cpt-…`, `sft-…`, `rl-…`, `val-…`, `test-…` (stable for a given seed) |
| `schema_version` | `"1.0"` |
| `split` | `train` / `validation` / `test` |
| `family` | normalized function name (proxy for "problem family") |
| `topic`, `concepts`, `difficulty` | topic, detected concepts, level 1–8 (0 = natural language) |
| `task_type` | see below |
| `provenance` | `source`, `source_id`, `revision`, `license`, `contamination` |

**CPT** (`task_type` ∈ `raw_code`, `lesson`, `nl_replay`) → a single extra field: `text`.
TinyStories stories (natural-language replay), plus raw code with examples as comments and
"lessons" (problem + solution + examples).

**SFT / validation / test** → `instruction` (the full prompt), `response` (the expected answer),
and depending on the type:

| `task_type` | expected answer | evaluation fields |
|---|---|---|
| `generate_function` | the complete function | `entry_point`, `tests` |
| `predict_output` | the exact stdout | `program` |
| `complete_code` | the missing line only | `entry_point`, `tests`, `context`, `placeholder` |
| `debug_code` | the fixed function | `entry_point`, `tests`, `buggy_code` |

**RL** → like SFT but **without `response`** (types `generate_function`, `complete_code`,
`debug_code`): the reward comes from executing the `tests`. Solutions live separately in `internal/`.

**Tests**: `{"args": [...], "kwargs": {...}, "expected": <value>}`. Non-JSON values are encoded as
`{"$tuple": [...]}`, `{"$set": [...]}`, `{"$dict": [[k, v], ...]}` — decode with
`data.values.decode`, compare with `data.values.equal` (strict types, float tolerance 1e-6).
For `complete_code`, replace `placeholder` in `context` with the produced line, then run the tests.

## What `data.validate` checks

sha256 and row counts vs manifest · JSON schema · unique ids, non-empty fields · no leak
train ↔ validation/test (source, family, code structure) nor validation ↔ test · all code
within BabyPython scope · every reference passes its tests, every `buggy_code` fails, every
predicted stdout is reproduced.

## Known limitations

- **Unmet quotas**: not every target in `configs/data_v1.yaml` is reached (mainly levels 1–4,
  and level 4 in particular, for lack of eligible problems). Nothing is made up to fill the gaps:
  details are in `manifest.json` → `shortfalls`.
- **Contamination**: all sources are public (MBPP, HumanEval… have probably been seen by base
  models). Validation and test only draw from the least "benchmark-like" sources
  (opc-sft-stage2, OpenCodeInstruct), but a private test set would be needed for a clean measurement.
- `family` is a proxy (function name), not a real problem taxonomy; the held-out compositions
  planned for the test set are not implemented yet.
- Execution is not sandboxed (subprocess + timeout), by choice.
