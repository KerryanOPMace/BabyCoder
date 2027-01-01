# BabyCoder

Teach the fundamentals of Python (the **BabyPython V1** subset: variables, conditions, loops,
functions, lists, strings, dictionaries…) to **small language models**, and compare how
different models and training recipes (CPT, SFT, RL, curriculum) acquire these skills.

## From choosing a model to its benchmark score

```mermaid
flowchart TD
    D[("Datasets v1<br/>cpt · sft · rl<br/>benchmark/validation · benchmark/test")]

    M["1. Base model selection<br/>and qualification"] --> B0["2. Baseline<br/>raw model evaluated"]
    B0 --> CPT["3. CPT<br/>continued pretraining<br/>→ Base checkpoint"]
    CPT --> SFT["4. SFT<br/>instruction fine-tuning<br/>→ Instruct checkpoint"]
    SFT --> RL["5. RL (optional)<br/>learning from execution<br/>→ RL checkpoint"]
    RL --> G["6. Freeze decisions"]
    SFT -.->|if no RL| G
    G --> T["7. Final benchmark<br/>single pass on test"]
    T --> R["8. Comparison and release"]

    D -. cpt/train .-> CPT
    D -. sft/train .-> SFT
    D -. rl/train .-> RL
    V{{"Validation<br/>benchmark/validation.jsonl"}}
    B0 -. measured .-> V
    CPT -. measured at each checkpoint .-> V
    SFT -. measured at each checkpoint .-> V
    RL -. measured .-> V
    V -. checkpoint / hyperparameter choice .-> G
    D -. benchmark/test<br/>locked .-> T
```

Dotted lines: data and measurement flows. The **validation** set is consulted throughout the
project to make decisions; the **test** set is opened only once, at the end.

### 1. Base model selection and qualification

Pick one or more small pretrained models (~30–100 M, 100–500 M, up to ~1 B parameters; a possible
first pilot: TinyStories-33M). Criteria: weights and license compatible with fine-tuning,
PyTorch/ROCm support, a tokenizer that handles whitespace and indentation well. Check that the
model fits on the GPU (RX 9070 GRE): BF16, memory, throughput over a few training steps. Record
its identifier, revision and what is known about its prior exposure to code.

### 2. Baseline

The **raw** model is evaluated on `benchmark/validation.jsonl` before any BabyCoder training.
This is the starting point (experiment **B0**): every later gain is measured against it.

### 3. CPT — continued pretraining → `Base` checkpoint

- **Data**: `cpt/train.jsonl` (raw code, lessons with problem + solution, ~15 % English stories
  to preserve natural language).
- **Objective**: next-token prediction on the whole text; the model absorbs Python syntax and
  structures.
- **Curriculum**: levels 1 → 7 introduced progressively, with ~20 % replay of earlier levels;
  a "mixed" control variant uses exactly the same examples in random order.
- Regular checkpoints, each measured on validation; the best one is kept.

### 4. SFT — supervised fine-tuning → `Instruct` checkpoint

- **Data**: `sft/train.jsonl` — four task types: write a function, predict an output, complete
  a line, fix a bug.
- **Objective**: learn to answer an instruction. The model reads the instruction but the loss
  is computed on the answer only.
- Starts from the `Base` checkpoint; a **no-CPT** variant (starting from the raw model) measures
  what CPT contributes.
- Checkpoints measured on validation.

### 5. RL — learning from execution (optional) → `RL` checkpoint

- **Data**: `rl/train.jsonl` — instructions + tests, **no solution**.
- The model proposes several answers per problem; they are executed; the reward depends on the
  tests passed (−1 for invalid syntax, out-of-scope code or timeout). Simple version first (keep
  the answers that pass and run SFT on them), then possibly DPO / GRPO.
- `internal/rl_reference.jsonl` is only used to check that every task is solvable.

### 6. Freeze decisions

During training, many choices are made by looking at validation scores. Before touching the test
set, all of them are written down and **no longer changed**:

1. **Which checkpoint to keep** — e.g. CPT saved a checkpoint every 1,000 steps and validation
   peaked at step 3,000: keep step 3,000, not the last one.
2. **Hyperparameters** — learning rate, batch size, number of epochs, full fine-tuning vs LoRA…
3. **Recipe** — CPT then SFT, or SFT only? Progressive curriculum or mixed order? RL stage or not?
4. **Evaluation protocol** — exact prompt format, how the answer is extracted from the model output,
   decoding settings (greedy or sampling, temperature, max tokens), random seeds. These affect the
   score, so they must be fixed in advance and identical for every model.

Why: if the test score were used to change anything (another checkpoint, a better prompt), the test
would become a second validation set and its score would be inflated. Once everything is frozen, the
test is run once and that number is reported as is. Improving the model afterwards means starting a
new experiment, ideally with a fresh test set.

### 7. Final benchmark

A single pass on `benchmark/test.jsonl`, for each kept checkpoint (raw, Base, Instruct, RL).
Automatic grading by execution:

| Task type | Passes if… |
|---|---|
| write a function / fix a bug | the produced function passes all `tests` |
| complete a line | the line inserted into `context` makes all `tests` pass |
| predict an output | the answer is exactly the output of `program` |

Metrics: valid syntax, BabyPython scope compliance, pass@1, results per level, task type and
concept, with confidence intervals; plus cost (GPU time, memory, latency).

### 8. Comparison and release

Experiments are compared against each other to answer the project's questions:

| Experiment | Start | CPT | SFT | Order |
|---|---|---|---|---|
| B0 | raw model | — | — | — |
| B1 | same base | yes | — | progressive |
| B2 | same base | yes | yes | progressive |
| B3 | same base | yes | yes | mixed |
| B4 | same base | — | yes | comparable to B2 |
| B5 (optional) | B2 checkpoint | | | RL |

B2 vs B3: does the curriculum help? B2 vs B4: does CPT help? B2 vs B0: what did the model learn?
Then the same grid on other base models. Selected models may be released (Hugging Face) after
license checks.

## Status

| Step | Status |
|---|---|
| Datasets v1 (`data/` pipeline, files in `datasets/v1/`) | ✅ done — see [datasets/README.md](datasets/README.md) |
| 1. Model selection / qualification | to do |
| 2–5. Training scripts (`training/`) | to do |
| 7. Evaluation script (`evaluation/`) | to do |

## Getting started

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock.txt

python -m data.sources                      # downloads the sources (~1.4 GB)
python -m data.generate --config configs/data_v1.yaml --seed 42 --output datasets/v1
python -m data.validate --input datasets/v1
python -m pytest tests
```
