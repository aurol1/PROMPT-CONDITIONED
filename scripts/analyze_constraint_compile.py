"""Replay compiled prompts and compute paired IFEval contrasts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from analyze_scoped_skill_followup import (
    cluster_key, cluster_sign_flip, clustered_bootstrap, require,
    task_index)
from real_rsi.constraint_compile import CONDITIONS, render_messages
from run_constraint_compile import (
    leak_strings, read_jsonl, runtime_config, select_tasks)
from run_scoped_skill_followup import config_matches
from score_ifeval import typed_key


def verify_renderer(rows, tasks):
    ids = leak_strings()
    checked = 0
    for row in rows:
        request = row["experiment_request"]
        meta = request["metadata"]
        condition = meta["condition"]
        require(condition in CONDITIONS, "unknown condition in response metadata")
        key = typed_key(meta["task_key"])
        require(key in tasks, "solver request references unknown task")
        prompt = tasks[key]["prompt"]
        require(request["messages"][1] == {"role": "user", "content": prompt},
                "solver user prompt differs from the official task prompt")
        expected = render_messages(condition, prompt)
        require(request["messages"] == expected,
                "solver messages differ from frozen compiler replay")
        blob = request["messages"][0]["content"]
        for instruction_id in ids:
            require(instruction_id not in blob,
                    "compiled system leaked an official instruction id")
        require("instruction_id_list" not in blob and "kwargs" not in blob,
                "compiled system contains hidden task metadata")
        checked += 1
    require(checked > 0, "no solver requests were available for renderer replay")
    return {"solver_requests": checked, "renderer_replay": "passed",
            "user_prompt_identity": "passed", "id_leakage": "passed"}


def paired_rows(scored, tasks):
    by_condition = defaultdict(dict)
    for row in scored:
        key = typed_key(row["task_key"])
        by_condition[row["condition"]][key] = row
    require(set(by_condition) == set(CONDITIONS), "condition set mismatch")
    keys = sorted(by_condition["incumbent"])
    for condition in CONDITIONS:
        require(sorted(by_condition[condition]) == keys,
                "condition is incomplete or misaligned")
    pairs = []
    for key in keys:
        task = tasks[key]
        pairs.append({
            "task_key": task["key"],
            "cluster": cluster_key(task),
            "incumbent": by_condition["incumbent"][key]["strict_prompt_success"],
            "brief": by_condition["brief"][key]["strict_prompt_success"],
            "compiled": by_condition["compiled"][key]["strict_prompt_success"],
        })
    counts = {
        condition: sum(bool(by_condition[condition][key]["strict_prompt_success"])
                       for key in keys)
        for condition in CONDITIONS
    }
    return pairs, counts, len(keys)


def analyze(run_dir):
    run_dir = Path(run_dir).resolve()
    rows = read_jsonl(run_dir / "responses.jsonl")
    scored = read_jsonl(run_dir / "scored.jsonl")
    tasks = task_index()
    runtime = runtime_config()
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    role = manifest.get("role")
    require(role in ("smoke", "reserve"), "run manifest role is not smoke or reserve")
    expected = 36 if role == "smoke" else 306
    require(len(rows) == expected, "response count mismatch for " + role)
    require(len(scored) == expected, "score count mismatch for " + role)
    require(manifest.get("expected_requests") == expected, "manifest expected_requests mismatch")
    plan_dir = run_dir / "plan_snapshot"
    freeze_path = run_dir / "execution_freeze.json"
    require(freeze_path.is_file(), "execution freeze artifact missing")
    execution = json.loads(freeze_path.read_text(encoding="utf-8"))
    require(execution.get("frozen_before_generate") is True, "execution freeze missing frozen_before_generate")
    require(config_matches(execution["runtime"], runtime), "compiler settings differ")
    require(execution.get("role") == role, "execution freeze role mismatch")
    panel = {task["key"] for task in select_tasks(plan_dir, role)}
    expected_cells = {(key, condition) for key in panel for condition in CONDITIONS}
    requests = {row["request_id"]: row["experiment_request"] for row in rows}
    require(len(requests) == len(rows) and {row["request_id"] for row in scored} == set(requests),
            "scored requests do not cover the generated responses")
    require({(row["task_key"], row["condition"]) for row in scored} == expected_cells,
            "scored conditions differ from the selected task panel")
    for row in scored:
        meta = requests[row["request_id"]]["metadata"]
        require((meta["task_key"], meta["condition"], meta["stage"]) == (row["task_key"], row["condition"], role),
                "score does not belong to its generated request")
    renderer = verify_renderer(rows, tasks)
    pairs, counts, n_tasks = paired_rows(scored, tasks)
    expected_tasks = 12 if role == "smoke" else 102
    require(n_tasks == expected_tasks, "paired task count mismatch")
    compiled = counts["compiled"]
    incumbent = counts["incumbent"]
    brief = counts["brief"]
    report = {
        "status": "checks_passed",
        "role": role,
        "responses": len(rows),
        "tasks": n_tasks,
        "renderer": renderer,
        "conditions": counts,
        "rates": {condition: counts[condition] / float(n_tasks) for condition in CONDITIONS},
        "primary_compiled_minus_incumbent": dict(
            clustered_bootstrap(pairs, "compiled", "incumbent"),
            sign_flip=cluster_sign_flip(pairs, "compiled", "incumbent")),
        "secondary_compiled_minus_brief": dict(
            clustered_bootstrap(pairs, "compiled", "brief"),
            sign_flip=cluster_sign_flip(pairs, "compiled", "brief")),
        "secondary_brief_minus_incumbent": dict(
            clustered_bootstrap(pairs, "brief", "incumbent"),
            sign_flip=cluster_sign_flip(pairs, "brief", "incumbent")),
        "go_heuristic": {
            "role": role,
            "compiled_ge_incumbent": compiled >= incumbent,
            "compiled_not_clearly_below_brief": compiled + 1 >= brief,
            "paper_claim": False,
            "note": "Smoke is a development gate only. Reserve is the unused confirmation panel.",
        },
        "pairs": pairs,
    }
    output = run_dir / "independent_analysis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.run)
    summary = {
        "status": report["status"],
        "role": report["role"],
        "tasks": report["tasks"],
        "conditions": report["conditions"],
        "primary_difference": report["primary_compiled_minus_incumbent"]["difference"],
        "go_heuristic": report["go_heuristic"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
