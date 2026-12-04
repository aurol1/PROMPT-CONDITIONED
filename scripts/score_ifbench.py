"""IFBench panel and adapter to AllenAI's strict checker (separate scoring Python)."""
import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment_settings import experiment_seed


def read_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_panel(root):
    if root is None:
        raise ValueError("IFBench needs --ifbench-root pointing to the official checkout")
    root = Path(root).resolve(strict=True)
    rows = read_rows(root / "data/IFBench_test.jsonl")
    ids = [int(row["key"]) for row in rows]
    if len(set(ids)) != len(rows) or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("duplicate IFBench question ID or prompt")
    return random.Random(experiment_seed("ifbench_sampling")).sample(sorted(rows, key=lambda r: int(r["key"])), 102)


def template_clusters(tasks):
    """Keep any two questions sharing a template in the same bootstrap cluster."""
    groups = []
    for task in tasks:
        ids = set(task["instruction_id_list"])
        touching = [group for group in groups if ids & group]
        groups = [group for group in groups if not ids & group]
        groups.append(ids.union(*touching))
    by_id = {item: "|".join(sorted(group)) for group in groups for item in group}
    return {row["key"]: by_id[row["instruction_id_list"][0]] for row in tasks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--responses", type=Path)
    p.add_argument("--scores", type=Path)
    args = p.parse_args()
    if bool(args.responses) != bool(args.scores):
        p.error("--responses and --scores must be supplied together")
    if sys.version_info < (3, 10):
        p.error("the official IFBench package requires a scoring Python >=3.10")
    sys.path.insert(0, str(args.root.resolve(strict=True)))
    import evaluation_lib as official
    from ifbench.instructions_registry import INSTRUCTION_DICT

    tasks = {row.key: row for row in official.read_prompt_list(str(args.panel))}
    for task in tasks.values():
        for instruction in task.instruction_id_list:
            if instruction not in INSTRUCTION_DICT:
                raise ValueError("unknown official IFBench instruction " + instruction)
    if args.responses is None:
        return
    records = []
    for row in read_rows(args.responses):
        meta = row["request"]["metadata"]
        task = tasks[meta["task_key"]]
        if row["request"]["messages"][-1] != {"role": "user", "content": task.prompt}:
            raise ValueError("IFBench prompt mismatch: " + row["request_id"])
        result = official.test_instruction_following_strict(task, {task.prompt: row["response"]})
        records.append({"request_id": row["request_id"],
                        "strict_prompt_success": result.follow_all_instructions,
                        "strict_instruction_success": result.follow_instruction_list})
    args.scores.write_text(json.dumps(records), encoding="utf-8")


if __name__ == "__main__":
    main()
