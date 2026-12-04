# Prompt-Conditioned Constraint Compilation for Instruction Following

The [compiler](src/real_rsi/constraint_compile.py) extracts explicit requirements from a user prompt and adds them to the system message in their original order. It keeps the user message intact.

| Experiment | Code |
| --- | --- |
| Compiled constraints and two IFEval baselines (Table 1) | [Constraint compilation](scripts/run_constraint_compile.py) |
| Learning and evaluating scoped skill cards (Table 2) | [Skill-card experiments](scripts/run_scoped_skill_followup.py) |
| Edit selection on executable tasks (Table 3) | [EditBench](src/editbench/) and [runner](scripts/run_editbench.py) |
| Evaluating frozen edit policies on held-out prompts (Table 4) | [Policy evaluation](scripts/run_ifeval_final_audit.py) |
| Multi-model comparisons, IFBench transfer and ablations | [Experiment runner](scripts/run_model_comparisons.py) and [IFBench scorer](scripts/score_ifbench.py) |
| Constraint composition and historical skill-card diagnostics | [Constraint composition](scripts/constraint_composition.py) and [historical skill cards](scripts/historical_skill_cards.py) |

Replace `<YOUR_SEED>` with an integer in [configs/seeds.json](configs/seeds.json) before running an experiment. The bundled IFEval split is fixed. Hash fields use the `<YOUR_HASH>` placeholder in [src/experiment_settings.py](src/experiment_settings.py).

To prepare the five-condition Qwen2.5-3B comparison on 102 IFEval prompts, run the following from the repository root.

```sh
python scripts/run_model_comparisons.py prepare --stage qwen3b-matrix
```

GPU inference uses [these dependencies](requirements-inference.txt) on Linux and local checkpoints specified by `LLAMA_MODEL`, `QWEN7B_MODEL` or `QWEN3B_MODEL`. Llama comparisons reuse the Table 1 reserve run at `runs/table1` or `PCC_LLAMA_REFERENCE`. IFBench stages take the [official checkout](https://github.com/allenai/IFBench) via `--ifbench-root`. Historical replay reads an existing confirmation run via `PCC_HISTORY_RUN`.
