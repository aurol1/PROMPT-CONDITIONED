"""Compute paired contrasts between frozen edit policies on held-out IFEval tasks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from prepare_ifeval_final_audit import CATEGORIES, CONDITIONS, STRATEGIES, DEFAULT_VENDOR, read_json
from run_ifeval_final_audit import verify_responses
from score_ifeval import read_jsonl


def require(ok, message):
    if not ok:
        raise ValueError(message)


def quantile(values, probability):
    values = sorted(values)
    position = probability * (len(values) - 1)
    left = int(position)
    right = min(left + 1, len(values) - 1)
    return values[left] + (values[right] - values[left]) * (position - left)


def summarize(records, protocol):
    matrix = {}
    for row in records:
        key = (row["group_id"], row["task_key"])
        values = matrix.setdefault(key, {})
        require(row["condition"] not in values, "Duplicate scored matrix cell")
        values[row["condition"]] = row
    require(set(g for g, _ in matrix) == set(CATEGORIES), "Missing source category")
    require(all(set(v) == set(CONDITIONS) for v in matrix.values()), "Incomplete six-condition matrix")
    by_group = {g: sorted([key for key in matrix if key[0] == g], key=lambda key: key[1]) for g in CATEGORIES}
    require({g: len(v) for g, v in by_group.items()} == protocol["task_counts"], "Task denominators differ")
    policies = {name: {g: name for g in CATEGORIES} for name in CONDITIONS}
    policies.update({name: protocol["policies"][name] for name in
                    ("source_by_group", "global_source_strategy", "source_positive_gate")})
    policies["uniform_edit_expectation"] = {g: None for g in CATEGORIES}
    metrics = {}
    for name, choices in policies.items():
        groups = {}
        for g, keys in by_group.items():
            group = {"tasks": len(keys), "selected_condition": choices[g]}
            for kind in ("strict", "loose"):
                prompt, instruction, instances = 0., 0., 0
                for key in keys:
                    selected = [matrix[key][choices[g]]] if choices[g] is not None else [matrix[key][s] for s in STRATEGIES]
                    prompt += sum(r[kind]["prompt_success"] for r in selected) / len(selected)
                    instruction += sum(sum(r[kind]["instruction_success"]) for r in selected) / len(selected)
                    instances += len(selected[0][kind]["instruction_success"])
                group[kind] = {"prompt_successes": prompt, "prompt_accuracy": prompt / len(keys),
                    "instruction_successes": instruction, "instruction_count": instances,
                    "instruction_accuracy": instruction / instances}
            groups[g] = group
        result = {"groups": groups, "interpretation": "expected uniform candidate score" if name == "uniform_edit_expectation" else "frozen policy score"}
        for kind in ("strict", "loose"):
            successes = sum(group[kind]["prompt_successes"] for group in groups.values())
            result[kind] = {"macro_prompt_accuracy": sum(group[kind]["prompt_accuracy"] for group in groups.values()) / 4,
                "task_weighted_prompt_accuracy": successes / len(matrix), "prompt_successes": successes,
                "tasks": len(matrix), "instruction_accuracy": sum(group[kind]["instruction_successes"] for group in groups.values()) /
                    sum(group[kind]["instruction_count"] for group in groups.values())}
        metrics[name] = result
    first, second = (protocol["policies"][name] for name in ("source_by_group", "global_source_strategy"))
    deltas = {g: [int(matrix[key][first[g]]["strict"]["prompt_success"]) -
                  int(matrix[key][second[g]]["strict"]["prompt_success"]) for key in keys]
              for g, keys in by_group.items()}
    macro = sum(sum(v) / len(v) for v in deltas.values()) / 4
    rng = random.Random(protocol["bootstrap_seed"])
    boot = []
    for _ in range(protocol["bootstrap_repetitions"]):
        boot.append(sum(sum(rng.choice(deltas[g]) for _ in deltas[g]) / len(deltas[g]) for g in CATEGORIES) / 4)
    primary = {"contrast": "source_by_group minus global_source_strategy", "endpoint": "strict_prompt",
        "category_macro_difference": macro, "conditional_task_bootstrap_95_interval": [quantile(boot, .025), quantile(boot, .975)],
        "task_weighted_difference": sum(map(sum, deltas.values())) / len(matrix),
        "improved_tasks": sum(x > 0 for v in deltas.values() for x in v),
        "regressed_tasks": sum(x < 0 for v in deltas.values() for x in v),
        "unchanged_tasks": sum(x == 0 for v in deltas.values() for x in v),
        "category_differences": {g: sum(v) / len(v) for g, v in deltas.items()},
        "same_selected_artifact_groups": [g for g in CATEGORIES if first[g] == second[g]],
        "bootstrap_repetitions": protocol["bootstrap_repetitions"], "bootstrap_seed": protocol["bootstrap_seed"],
        "interval_scope": "Conditional on fixed model, source labels, artifacts and four categories; assumes task exchangeability within category. Not a new-category or source-training uncertainty interval."}
    patch_rows = []
    for g, keys in by_group.items():
        for strategy in STRATEGIES:
            changes = [int(matrix[key][strategy]["strict"]["prompt_success"]) -
                       int(matrix[key]["incumbent"]["strict"]["prompt_success"]) for key in keys]
            patch_rows.append({"group": g, "strategy": strategy, "new_tasks": len(keys),
                "source_gain": protocol["source_gains"][g][strategy], "new_task_gain": sum(changes) / len(changes),
                "improved": sum(x > 0 for x in changes), "regressed": sum(x < 0 for x in changes),
                "unchanged": sum(x == 0 for x in changes)})
    baseline_contrasts = {}
    for name, choices in policies.items():
        if name == "uniform_edit_expectation":
            continue
        baseline_contrasts[name] = {}
        for baseline in ("incumbent", "no_skill"):
            groups = {}
            for g, keys in by_group.items():
                changes = [int(matrix[key][choices[g]]["strict"]["prompt_success"]) -
                           int(matrix[key][baseline]["strict"]["prompt_success"]) for key in keys]
                groups[g] = {"tasks": len(keys), "gain": sum(changes) / len(changes),
                    "improved": sum(x > 0 for x in changes), "regressed": sum(x < 0 for x in changes),
                    "unchanged": sum(x == 0 for x in changes)}
            baseline_contrasts[name][baseline] = {"category_macro_gain": sum(g["gain"] for g in groups.values()) / 4,
                "task_weighted_gain": sum(g["improved"] - g["regressed"] for g in groups.values()) / len(matrix),
                "improved": sum(g["improved"] for g in groups.values()),
                "regressed": sum(g["regressed"] for g in groups.values()), "groups": groups,
                "scope": "Descriptive secondary contrast; no replacement of the prespecified primary endpoint."}
    oracle_choices, oracle_successes = {}, {}
    for g, keys in by_group.items():
        available = ("incumbent",) + STRATEGIES
        counts = {s: sum(matrix[key][s]["strict"]["prompt_success"] for key in keys) for s in available}
        oracle_choices[g] = max(available, key=lambda s: counts[s])
        oracle_successes[g] = counts[oracle_choices[g]]
    oracle = {"category_choices": oracle_choices, "category_successes": oracle_successes,
        "successes": sum(oracle_successes.values()), "tasks": len(matrix),
        "macro_accuracy": sum(oracle_successes[g] / len(by_group[g]) for g in CATEGORIES) / 4,
        "scope": "Posthoc per-category best observed artifact, including incumbent, chosen on these same final labels. Optimistic diagnostic upper bound within this finite pool; not an executable source-only policy or validated gain."}
    return {"primary": primary, "policies": metrics, "candidate_generalization": patch_rows,
            "secondary_baseline_contrasts": baseline_contrasts,
            "posthoc_category_oracle": oracle,
            "source_selection_ties": {g: [s for s in STRATEGIES if protocol["source_gains"][g][s] ==
                max(protocol["source_gains"][g].values())] for g in CATEGORIES},
            "matrix_tasks": len(matrix), "matrix_cells": len(records),
            "truncations_by_condition": dict(Counter(r["condition"] for r in records if r["truncated"]))}


def analyze(directory):
    run = Path(directory).resolve()
    if not (run / "plan_snapshot").is_dir():
        run = run / "run"
    require(read_json(run / "completion.json")["status"] == "complete", "Final audit did not complete")
    protocol, tasks, completed, timing = verify_responses(run / "plan_snapshot", run, DEFAULT_VENDOR)
    cases = read_jsonl(run / "scored/per_case.jsonl")
    require(len(cases) == len(completed) and {r["request_id"] for r in cases} == set(completed),
            "Scored rows differ from the completed request matrix")
    task_map = {t["task"]["key"]: t["task"] for t in tasks}
    for case in cases:
        rid = case["request_id"]
        raw = completed[rid]
        require(all(case[k] == v for k, v in raw["request"]["metadata"].items()), "Scored role/condition differs")
        require(case["prompt_tokens"] == raw["prompt_tokens"] == len(raw["prompt_token_ids"])
                and case["output_tokens"] == raw["output_tokens"] == len(raw["generated_token_ids"]), "Token count differs")
        require(raw["prompt_tokens"] + raw["output_tokens"] <= 4096 and raw["output_tokens"] <= 1024, "Token cap exceeded")
        require(case["truncated"] == raw["truncated"] == (raw["finish_reason"] == "length"), "Truncation flag differs")
        for kind in ("strict", "loose"):
            values = case[kind]["instruction_success"]
            require(len(values) == len(task_map[case["task_key"]]["instruction_id_list"])
                    and all(type(x) is bool for x in values) and type(case[kind]["prompt_success"]) is bool
                    and case[kind]["prompt_success"] == all(values), "Checker flag aggregation differs")
    cost = {"requests": len(completed), "input_tokens": timing["physical_prompt_tokens"],
            "output_tokens": timing["physical_output_tokens"], "generation_seconds": timing["inference_batch_seconds"],
            "session_seconds": timing["total_session_elapsed_s"], "batches": timing["recorded_physical_batches"],
            "truncated_calls": sum(r["truncated"] for r in cases)}
    return {"status": "complete", "cost": cost, "source_collection_cost": protocol["source_screen_total_cost"],
            **summarize(cases, protocol)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze(args.directory)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "primary", "cost")}, indent=2))
