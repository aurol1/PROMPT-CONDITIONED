"""Evaluate incumbent, brief and compiled system prompts on the IFEval split."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from real_rsi.constraint_compile import (
    CONDITIONS, BRIEF, INCUMBENT_SYSTEM, compiler_spec,
    extraction_record, render_messages)
from run_scoped_skill_followup import (
    load_design, make_request, score_one, now, canonical, read_jsonl, append_jsonl, save_split_snapshot)
from score_ifeval import load_official_evaluator, typed_key, verify_vendor
from experiment_settings import experiment_seed


SOLVER_CAP = 1024
TOKEN_CAP = 4096
BATCH_SIZE = 4
SMOKE_TASK_KEYS = (19, 24, 136, 179, 181, 202, 240, 247, 260, 288, 340, 1000)
ROLES = ("smoke", "reserve")


def runtime_config():
    return {
        "schema": "constraint_compile_v1",
        "conditions": list(CONDITIONS),
        "smoke_task_keys": list(SMOKE_TASK_KEYS),
        "solver_max_new_tokens": SOLVER_CAP,
        "token_cap": TOKEN_CAP,
        "batch_size": BATCH_SIZE,
        "attention": "sdpa",
        "request_order_seed": experiment_seed("compile_request_order"),
        "compiler_spec": compiler_spec(),
        "brief": BRIEF,
        "incumbent_system": INCUMBENT_SYSTEM,
    }


def official_tasks():
    return {typed_key(row["key"]): row for row in read_jsonl(ROOT / "vendor/ifeval/data/input_data.jsonl")}


def select_tasks(plan_dir, role):
    plan_dir, rows, roles = load_design(plan_dir)
    official = official_tasks()
    if role == "smoke":
        selected = []
        historical = {typed_key(r["task_key"]) for r in roles["historical_development"]}
        for key in SMOKE_TASK_KEYS:
            typed = typed_key(key)
            if typed not in historical:
                raise ValueError("smoke key is not in historical_development: " + str(key))
            selected.append(official[typed])
        if len(selected) != 12:
            raise ValueError("smoke panel must contain 12 tasks")
        return selected
    if role != "reserve":
        raise ValueError("unknown role: " + role)
    selected = [official[typed_key(r["task_key"])] for r in roles["reserve"]]
    selected.sort(key=lambda row: typed_key(row["key"]))
    if len(selected) != 102:
        raise ValueError("reserve panel must contain 102 tasks")
    return selected


def leak_strings():
    ids = set()
    for row in official_tasks().values():
        ids.update(row["instruction_id_list"])
    return tuple(sorted(ids))


def assert_no_leakage(messages, prompt):
    if messages[1] != {"role": "user", "content": prompt}:
        raise ValueError("solver user prompt differs from the frozen task prompt")
    blob = messages[0]["content"]
    for instruction_id in leak_strings():
        if instruction_id in blob:
            raise ValueError("compiled system contains an official instruction id: " + instruction_id)
    if "instruction_id_list" in blob or "kwargs" in blob:
        raise ValueError("compiled system contains hidden task metadata")


class CompileRunner(object):
    def __init__(self, plan_dir, out_dir, backend, vendor=None, evaluator=None,
                 wall_time_cap_seconds=None, started_monotonic=None, role="smoke"):
        if role not in ROLES:
            raise ValueError("unknown role: " + role)
        self.plan_dir = Path(plan_dir).resolve()
        self.out = Path(out_dir).resolve()
        self.backend = backend
        self.vendor = Path(vendor or ROOT / "vendor/ifeval").resolve()
        verify_vendor(self.vendor)
        self.role = role
        self.out.mkdir(parents=True, exist_ok=True)
        if any(path.name != "backend" for path in self.out.iterdir()):
            raise ValueError("output directory must be empty")
        self.runtime = runtime_config()
        _, split_rows, _ = load_design(self.plan_dir)
        self.evaluator = evaluator if evaluator is not None else load_official_evaluator(self.vendor)
        self.call_index = 0
        self.events = []
        self.raw_rows = []
        self._request_ids = set()
        self.started = time.perf_counter() if started_monotonic is None else started_monotonic
        self.wall_time_cap_seconds = wall_time_cap_seconds
        freeze = {
            "runtime": self.runtime,
            "role": self.role,
            "conditions": list(CONDITIONS),
            "smoke_task_keys": list(SMOKE_TASK_KEYS),
            "created_at_utc": now(),
            "frozen_before_generate": True,
        }
        (self.out / "execution_freeze.json").write_bytes(canonical(freeze))
        save_split_snapshot(self.out, split_rows)
        self.event("frozen_before_generate", role=self.role)

    def event(self, kind, **fields):
        row = dict(fields, event=kind, at=now(), index=len(self.events))
        self.events.append(row)
        append_jsonl(self.out / "events.jsonl", row)

    def infer(self, requests):
        if (self.wall_time_cap_seconds is not None and
                time.perf_counter() - self.started >= self.wall_time_cap_seconds):
            self.event("run_stopped", reason="wall_time_cap_before_dispatch",
                       cap_seconds=self.wall_time_cap_seconds)
            raise RuntimeError("frozen wall-time cap reached before dispatch")
        for request in requests:
            request_id = request["request_id"]
            if request_id in self._request_ids:
                raise ValueError("duplicate request ID across dispatches: " + request_id)
            self._request_ids.add(request_id)
        rows = self.backend.generate(requests)
        if len(rows) != len(requests):
            raise RuntimeError("backend returned incomplete request batch")
        for row, request in zip(rows, requests):
            if row.get("status") != "complete" or row.get("request_id") != request["request_id"]:
                raise RuntimeError("backend row identity/status mismatch")
            if row.get("cache_hit"):
                raise RuntimeError("cache hits are forbidden during fresh collection")
            row["experiment_request"] = request
            self.raw_rows.append(row)
            append_jsonl(self.out / "responses.jsonl", row)
        return rows

    def build_requests(self, tasks):
        requests = []
        for task in tasks:
            prompt = task["prompt"]
            record = extraction_record(prompt)
            for condition in CONDITIONS:
                messages = render_messages(condition, prompt)
                assert_no_leakage(messages, prompt)
                self.call_index += 1
                rid = "compile-{}-{:05d}-{}-{}".format(
                    self.role, self.call_index, task["key"], condition)
                metadata = {
                    "stage": self.role,
                    "condition": condition,
                    "task_key": task["key"],
                    "clause_count": record["clause_count"],
                    "match_count": record["match_count"],
                }
                if condition == "compiled":
                    metadata["extracted_tags"] = record["tags"]
                requests.append(make_request(rid, messages, SOLVER_CAP, metadata))
        random.Random(self.runtime["request_order_seed"]).shuffle(requests)
        return requests

    def score_rows(self, rows, task_index):
        scored = []
        for row in rows:
            metadata = row["experiment_request"]["metadata"]
            task = task_index[typed_key(metadata["task_key"])]
            score = score_one(self.evaluator, task, row["response"])
            scored.append({
                "request_id": row["request_id"],
                "task_key": task["key"],
                "condition": metadata["condition"],
                "stage": metadata["stage"],
                "clause_count": metadata.get("clause_count"),
                "truncated": bool(row.get("truncated")),
                "prompt_tokens": row.get("prompt_tokens"),
                "output_tokens": row.get("output_tokens"),
                **score,
            })
        for row in scored:
            append_jsonl(self.out / "scored.jsonl", row)
        return scored

    def run(self):
        tasks = select_tasks(self.plan_dir, self.role)
        official = official_tasks()
        expected = 12 if self.role == "smoke" else 102
        if len(tasks) != expected:
            raise ValueError("unexpected task count for " + self.role)
        requests = self.build_requests(tasks)
        expected_requests = expected * len(CONDITIONS)
        if len(requests) != expected_requests:
            raise ValueError("unexpected request count")
        self.event("generation_started", tasks=len(tasks), requests=len(requests), role=self.role)
        results = []
        for start in range(0, len(requests), BATCH_SIZE):
            results.extend(self.infer(requests[start:start + BATCH_SIZE]))
        scored = self.score_rows(results, official)
        counts = {
            condition: sum(1 for row in scored if row["condition"] == condition and row["strict_prompt_success"])
            for condition in CONDITIONS
        }
        summary = {
            "status": "complete",
            "role": self.role,
            "tasks": len(tasks),
            "requests": len(scored),
            "conditions": counts,
            "elapsed_seconds": time.perf_counter() - self.started,
        }
        (self.out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._write_manifest("complete")
        self.event("generation_completed", **counts)
        return summary

    def _write_manifest(self, status):
        manifest = {
            "schema": "constraint_compile_run_v1",
            "status": status,
            "role": self.role,
            "expected_requests": (12 if self.role == "smoke" else 102) * len(CONDITIONS),
            "raw_rows": len(self.raw_rows),
            "elapsed_seconds": time.perf_counter() - self.started,
            "wall_time_cap_seconds": self.wall_time_cap_seconds,
            "created_at_utc": now(),
        }
        (self.out / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/ifeval")
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--wall-time-cap", type=float)
    args = parser.parse_args()
    if not args.model:
        raise SystemExit("--model is required for GPU runs; use unit tests with a fake backend for CPU checks")
    if args.role == "smoke":
        wall_cap = args.wall_time_cap if args.wall_time_cap is not None else 1800.0
    else:
        wall_cap = args.wall_time_cap if args.wall_time_cap is not None else 5400.0
    from real_rsi.transformers_backend import Backend
    backend_out = args.out / "backend"
    process_started = time.perf_counter()
    backend = Backend(args.model, backend_out, batch_size=BATCH_SIZE, attention="sdpa")
    try:
        runner = CompileRunner(args.plan, args.out, backend, args.vendor,
                               wall_time_cap_seconds=wall_cap,
                               started_monotonic=process_started, role=args.role)
        summary = runner.run()
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
