"""Generate and score the six fixed guidance conditions for Table 4."""
import argparse
import json
import signal
from pathlib import Path

from prepare_ifeval_final_audit import DEFAULT_PLAN, DEFAULT_VENDOR, prepare, read_json, validate_plan, write_rows
from run_transformers_requests import atomic_json, build_parser, load_responses, record_run_id, run as infer, validate_resume
from score_ifeval import load_official_evaluator, runtime_summary


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_responses(plan, out, vendor):
    protocol, tasks, requests = validate_plan(plan, vendor)
    response_path = out / "responses.jsonl"
    manifest = read_json(out / "responses.jsonl.manifest.json")
    require(manifest["status"] == "complete" and not manifest.get("pending_batch")
            and not manifest.get("interrupted_batches"), "Response matrix incomplete or interrupted")
    validate_resume(manifest, manifest["identity"])
    config = manifest["identity"]["config"]
    require(config["batch_size"] == protocol["batch_size"] and config["attention"] == protocol["attention"]
            and config["token_cap"] == 4096 and not config["do_sample"] and config["num_beams"] == 1,
            "Decoding settings differ from the final audit")
    run_id = record_run_id(manifest)
    completed, repair = load_responses(response_path, requests, run_id)
    require(repair is None and len(completed) == len(requests), "Missing or uncommitted matrix cells")
    expected = {r["request_id"]: r for r in requests}
    for key, row in completed.items():
        require(row["request"] == expected[key] and row["metadata"] == expected[key]["metadata"], "Changed request metadata")
        require(row["prompt_tokens"] == len(row["prompt_token_ids"])
                and row["output_tokens"] == len(row["generated_token_ids"])
                and row["output_tokens"] <= 1024 and row["prompt_tokens"] + row["output_tokens"] <= 4096,
                "Invalid token record")
    timing = runtime_summary(list(completed.values()), response_path, run_id)
    require(timing["physical_generated_requests"] == len(requests), "Physical calls differ from frozen budget")
    require(timing["physical_prompt_tokens"] == sum(r["prompt_tokens"] for r in completed.values())
            and timing["physical_output_tokens"] == sum(r["output_tokens"] for r in completed.values()),
            "Physical token accounting differs")
    return protocol, tasks, completed, timing


def score(plan, out, vendor):
    protocol, tasks, completed, timing = verify_responses(plan, out, vendor)
    evaluator = load_official_evaluator(vendor)
    by_key = {t["task"]["key"]: t["task"] for t in tasks}
    records = []
    for row in completed.values():
        task = by_key[row["metadata"]["task_key"]]
        inp = evaluator.InputExample(**task)
        record = {"request_id": row["request_id"], **row["metadata"],
                  "truncated": row["truncated"],
                  "prompt_tokens": row["prompt_tokens"], "output_tokens": row["output_tokens"]}
        for kind in ("strict", "loose"):
            flags = getattr(evaluator, "test_instruction_following_" + kind)(inp, {task["prompt"]: row["response"]})
            require(len(flags.follow_instruction_list) == len(task["instruction_id_list"]), "Checker shape differs")
            record[kind] = {"prompt_success": bool(flags.follow_all_instructions),
                            "instruction_success": list(flags.follow_instruction_list)}
        records.append(record)
    scored = out / "scored"
    scored.mkdir(exist_ok=False)
    write_rows(scored / "per_case.jsonl", records)
    atomic_json(scored / "summary.json", {"status": "complete", "scored_responses": len(records),
                "runtime": timing, "source_cost": protocol["source_screen_total_cost"]})
    print(json.dumps({"status": "complete", "scored_responses": len(records), "runtime": timing}), flush=True)


def execute(plan, out, model, vendor):
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "plan_snapshot"
    protocol, _, _ = prepare(snapshot, plan, vendor)

    def deadline(signum, frame):
        raise TimeoutError("Final audit reached its frozen 90-minute wall-time limit")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(protocol["wall_time_cap_seconds"])
    try:
        args = build_parser().parse_args(["--model", str(model), "--input", str(snapshot / "requests.jsonl"),
                "--output", str(out / "responses.jsonl"), "--batch-size", str(protocol["batch_size"]),
                "--attention", protocol["attention"]])
        infer(args)
        signal.alarm(0)
        score(snapshot, out, vendor)
        atomic_json(out / "completion.json", {"status": "complete"})
    except BaseException as exc:
        atomic_json(out / "completion.json", {"status": "failed", "error": str(exc)})
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--vendor", type=Path, default=DEFAULT_VENDOR)
    args = parser.parse_args()
    if args.validate_only:
        protocol, tasks, requests = validate_plan(args.plan, args.vendor)
        print(json.dumps({"status": "plan_validated", "tasks": len(tasks), "requests": len(requests)}))
    else:
        require(args.out is not None and args.model is not None, "--out and --model are required")
        execute(args.plan, args.out, args.model, args.vendor)
