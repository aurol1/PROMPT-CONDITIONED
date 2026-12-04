"""Prepare the held-out IFEval prompts and six guidance conditions for Table 4."""
import argparse
import json
import random
from pathlib import Path

from score_ifeval import read_jsonl, verify_vendor
from experiment_settings import SEED_PLACEHOLDER, experiment_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = ROOT / "configs/frozen_policy"
DEFAULT_VENDOR = ROOT / "vendor/ifeval"
CATEGORIES = ("change_case", "combination", "length_constraints", "language")
STRATEGIES = ("decompose_check", "observed_failure", "minimal_patch", "compact_planning")
CONDITIONS = ("no_skill", "incumbent") + STRATEGIES


def choose_policies(gains):
    if set(gains) != set(CATEGORIES) or any(set(v) != set(STRATEGIES) for v in gains.values()):
        raise ValueError("All four groups and all four source strategies are required")
    selected = {group: max(STRATEGIES, key=lambda s: gains[group][s]) for group in CATEGORIES}
    means = {s: sum(gains[g][s] for g in CATEGORIES) / 4 for s in STRATEGIES}
    global_strategy = max(STRATEGIES, key=lambda s: means[s])
    return {"source_by_group": selected,
            "global_source_strategy": {g: global_strategy for g in CATEGORIES},
            "source_positive_gate": {g: selected[g] if gains[g][selected[g]] > 0 else "incumbent"
                                     for g in CATEGORIES},
            "global_strategy_source_means": means}


def read_json(path):
    return json.loads(path.read_bytes())


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def build_tasks(official, split, excluded):
    groups = {row["task_key"]: row["component_id"] for row in split}
    if (len(groups) != len(split) or len(official) != 541 or len(groups) != 541
            or set(groups) != {r["key"] for r in official}):
        raise ValueError("The split must cover all 541 official tasks")
    if len(excluded) != 80 or not excluded <= groups.keys():
        raise ValueError("Expected 80 distinct previously used tasks")
    used = {groups[k] for k in excluded}
    tasks = []
    for task in sorted(official, key=lambda row: row["key"]):
        categories = {label.split(":", 1)[0] for label in task["instruction_id_list"]}
        component = groups[task["key"]]
        if len(categories) == 1 and categories <= set(CATEGORIES) and component not in used:
            tasks.append({"task": task, "group_id": next(iter(categories)),
                          "component_id": component, "role": "frozen_final_audit"})
    return tasks


def make_requests(tasks, guidance, seed, generation_seed=SEED_PLACEHOLDER):
    rng = random.Random(experiment_seed("final_audit_request_order", seed))
    generation_seed = experiment_seed("generation", generation_seed)
    ordered = list(tasks)
    rng.shuffle(ordered)
    requests = []
    for item in ordered:
        task, group = item["task"], item["group_id"]
        conditions = list(CONDITIONS)
        rng.shuffle(conditions)
        for condition in conditions:
            requests.append({"request_id": "final:{}:{}".format(task["key"], condition),
                "messages": [{"role": "system", "content": guidance[group][condition]},
                             {"role": "user", "content": task["prompt"]}],
                "max_new_tokens": 1024, "seed": generation_seed,
                "metadata": {"task_key": task["key"], "group_id": group,
                             "condition": condition, "role": "frozen_final_audit"}})
    return requests


def validate_plan(plan, vendor):
    verify_vendor(vendor)
    protocol = read_json(plan / "protocol.json")
    guidance = read_json(plan / "guidance.json")
    excluded = set(read_json(plan / "boundary.json")["excluded_task_keys"])
    split = read_jsonl(ROOT / "configs/ifeval_split/split_manifest.jsonl")
    tasks = build_tasks(read_jsonl(vendor / "data/input_data.jsonl"), split, excluded)
    counts = {g: sum(t["group_id"] == g for t in tasks) for g in CATEGORIES}
    if counts != protocol["task_counts"] or list(counts.values()) != [20, 14, 32, 5]:
        raise ValueError("Held-out category counts differ")
    if protocol["policies"] != choose_policies(protocol["source_gains"]):
        raise ValueError("Selection differs from the source gains")
    if (protocol["conditions"] != list(CONDITIONS) or protocol["category_order"] != list(CATEGORIES)
            or set(guidance) != set(CATEGORIES) or any(set(guidance[g]) != set(CONDITIONS) for g in CATEGORIES)):
        raise ValueError("Expected six guidance conditions in each category")
    task_file, request_file = plan / "tasks.jsonl", plan / "requests.jsonl"
    saved_requests = read_jsonl(request_file) if request_file.is_file() else None
    generation_seed = protocol.get("generation_seed", SEED_PLACEHOLDER)
    if "generation_seed" not in protocol and saved_requests:
        generation_seed = saved_requests[0].get("seed", SEED_PLACEHOLDER)
    protocol["generation_seed"] = experiment_seed("generation", generation_seed)
    protocol["request_order_seed"] = experiment_seed("final_audit_request_order", protocol["request_order_seed"])
    protocol["bootstrap_seed"] = experiment_seed("final_audit_bootstrap", protocol["bootstrap_seed"])
    requests = make_requests(tasks, guidance, protocol["request_order_seed"], protocol["generation_seed"])
    if len(requests) != protocol["requests"] or protocol["max_input_plus_output_tokens"] != len(requests) * 4096:
        raise ValueError("Incorrect request budget")
    if task_file.exists() or request_file.exists():
        if saved_requests != requests:
            raise ValueError("Frozen request matrix differs")
        fields = ("task", "group_id", "role")
        if not task_file.is_file() or [tuple(t[k] for k in fields) for t in read_jsonl(task_file)] != [
                tuple(t[k] for k in fields) for t in tasks]:
            raise ValueError("Held-out tasks differ")
    return protocol, tasks, requests


def prepare(out, plan=DEFAULT_PLAN, vendor=DEFAULT_VENDOR):
    protocol, tasks, requests = validate_plan(plan, vendor)
    out.mkdir(parents=True, exist_ok=False)
    boundary = {"excluded_task_keys": read_json(plan / "boundary.json")["excluded_task_keys"]}
    (out / "boundary.json").write_text(json.dumps(boundary, indent=2) + "\n", encoding="utf-8")
    (out / "guidance.json").write_bytes((plan / "guidance.json").read_bytes())
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    write_rows(out / "tasks.jsonl", tasks)
    write_rows(out / "requests.jsonl", requests)
    return protocol, tasks, requests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/table4/plan")
    args = parser.parse_args()
    _, tasks, requests = prepare(args.output)
    print(json.dumps({"tasks": len(tasks), "requests": len(requests)}))
