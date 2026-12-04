"""Score paired IFEval development responses with the official strict and loose checks."""
import argparse
import __future__
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import types


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiment_settings import experiment_seed
from run_transformers_requests import record_run_id

VARIANTS = ("no_skill", "initial_skill")
COMPAT_STRING_METHOD_SITES = {
    ("removeprefix", 460, 460, "**"), ("removesuffix", 460, 460, "**"),
    ("removeprefix", 893, 894, "```json"), ("removeprefix", 893, 895, "```Json"),
    ("removeprefix", 893, 896, "```JSON"), ("removeprefix", 893, 897, "```"),
    ("removesuffix", 893, 898, "```"),
}


def string_removeprefix(value, prefix):
    """Python 3.9 str.removeprefix semantics for the pinned string operands."""
    if not isinstance(value, str) or not isinstance(prefix, str):
        raise TypeError("removeprefix requires string operands")
    return value[len(prefix):] if value.startswith(prefix) else value[:]


def string_removesuffix(value, suffix):
    """Remove one matching suffix; the empty suffix must preserve the string."""
    if not isinstance(value, str) or not isinstance(suffix, str):
        raise TypeError("removesuffix requires string operands")
    return value[:-len(suffix)] if suffix and value.endswith(suffix) else value[:]


def compile_instructions_compat(source, filename):
    """Transform only the seven pinned method calls; fail closed on source drift."""
    tree = ast.parse(source, filename=filename)
    found = []
    helper_names = {"removeprefix": "_ifeval_py38_removeprefix",
                    "removesuffix": "_ifeval_py38_removesuffix"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in helper_names.values():
            raise ValueError("compatibility helper name collides with official source")
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in helper_names):
            if (len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.Constant)
                    or not isinstance(node.args[0].value, str)):
                raise ValueError("unexpected official string-method call shape")
            found.append((node.func.attr, node.lineno, node.end_lineno, node.args[0].value))
    if len(found) != 7 or set(found) != COMPAT_STRING_METHOD_SITES:
        raise ValueError("official string-method locations changed; review compatibility transform")
    class ReplaceStringMethods(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr in helper_names:
                replacement = ast.Call(func=ast.Name(id=helper_names[node.func.attr], ctx=ast.Load()),
                                       args=[node.func.value, node.args[0]], keywords=[])
                return ast.copy_location(replacement, node)
            return node
    tree = ast.fix_missing_locations(ReplaceStringMethods().visit(tree))
    return compile(tree, filename, "exec", flags=__future__.annotations.compiler_flag,
                   dont_inherit=True), sorted(found)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("{}:{} is not an object".format(path, line_number))
        rows.append(row)
    return rows


def typed_key(value):
    if type(value) not in (str, int):
        raise ValueError("task key must be an int or string")
    return type(value).__name__, value


def verify_vendor(vendor):
    vendor = Path(vendor).resolve()
    for name in ("evaluation_lib.py", "instructions.py", "instructions_registry.py",
                 "instructions_util.py", "data/input_data.jsonl"):
        if not (vendor / name).is_file():
            raise FileNotFoundError(vendor / name)


def load_official_evaluator(vendor, force_string_compat=False):
    """Namespace mapping changes import resolution, never evaluator source."""
    vendor = Path(vendor).resolve()
    package_name = "instruction_following_eval"
    for name, module in list(sys.modules.items()):
        if name == package_name or name.startswith(package_name + "."):
            module_file = getattr(module, "__file__", None)
            module_paths = [Path(p).resolve() for p in getattr(module, "__path__", [])]
            if module_file and vendor not in Path(module_file).resolve().parents:
                raise ValueError("another instruction_following_eval package is already loaded")
            if module_paths and module_paths != [vendor]:
                raise ValueError("another instruction_following_eval namespace is already loaded")
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(vendor)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    from langdetect import DetectorFactory
    DetectorFactory.seed = experiment_seed("langdetect")
    if sys.version_info < (3, 9) or force_string_compat:
        importlib.import_module(package_name + ".instructions_util")
        instructions_name = package_name + ".instructions"
        if instructions_name not in sys.modules:
            instructions_path = vendor / "instructions.py"
            spec = importlib.util.spec_from_file_location(instructions_name, instructions_path)
            instructions = importlib.util.module_from_spec(spec)
            code, sites = compile_instructions_compat(instructions_path.read_bytes(), str(instructions_path))
            instructions.__dict__.update(_ifeval_py38_removeprefix=string_removeprefix,
                                         _ifeval_py38_removesuffix=string_removesuffix,
                                         _ifeval_compatibility_sites=sites)
            sys.modules[instructions_name] = instructions
            try:
                exec(code, instructions.__dict__)
            except BaseException:
                sys.modules.pop(instructions_name, None)
                raise
            setattr(sys.modules[package_name], "instructions", instructions)
        elif not hasattr(sys.modules[instructions_name], "_ifeval_compatibility_sites"):
            raise ValueError("instructions already loaded without required compatibility transform")
    # IFEval uses list[str] annotations on Python 3.8.
    name = package_name + ".evaluation_lib"
    if name not in sys.modules:
        module = load_with_postponed_annotations(name, vendor / "evaluation_lib.py")
        setattr(sys.modules[package_name], "evaluation_lib", module)
    return sys.modules[name]


def load_with_postponed_annotations(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        code = compile(Path(path).read_bytes(), str(path), "exec",
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)
        exec(code, module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_frozen_plan(split_path, vendor):
    split_path = Path(split_path).resolve()
    directory = split_path.parent
    plan_manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    official_tasks = {typed_key(row["key"]): row for row in
                      read_jsonl(Path(vendor) / "data" / "input_data.jsonl")}
    tasks = {}
    for row in read_jsonl(split_path):
        key = typed_key(row["source_key"])
        if key in tasks:
            raise ValueError("duplicate task key in split")
        official = official_tasks.get(key)
        if not official or any(row.get(field) != official.get(field)
                               for field in ("prompt", "instruction_id_list", "kwargs")):
            raise ValueError("split task differs from pinned official data")
        tasks[key] = row
    if set(tasks) != set(official_tasks):
        raise ValueError("split does not cover the pinned official dataset")
    expected = {}
    paired = defaultdict(set)
    for request in read_jsonl(directory / "requests.jsonl"):
        request_id = request["request_id"]
        if request_id in expected:
            raise ValueError("duplicate request ID in frozen plan")
        metadata = request.get("metadata", {})
        key = typed_key(metadata.get("task_key"))
        task = tasks.get(key)
        if metadata.get("role") != "development" or not task or task.get("role") != "development":
            raise ValueError("non-development or unknown task in request plan")
        variant = metadata.get("variant")
        if variant not in VARIANTS or variant in paired[key]:
            raise ValueError("unknown or repeated variant for a task")
        messages = request.get("messages", [])
        if len(messages) != 2 or messages[0].get("role") != "system" or messages[1] != {
                "role": "user", "content": task["prompt"]}:
            raise ValueError("request task prompt mismatch")
        expected_system = plan_manifest["frozen_prompts"]["system_prompts_by_variant"][variant]
        if messages[0].get("content") != expected_system:
            raise ValueError("request system prompt mismatch")
        expected[request_id] = request
        paired[key].add(variant)
    development_keys = {key for key, task in tasks.items() if task.get("role") == "development"}
    if set(paired) != development_keys or any(variants != set(VARIANTS) for variants in paired.values()):
        raise ValueError("frozen request plan does not pair every development task exactly once")
    return tasks, expected, plan_manifest


def validate_responses(rows, expected, tasks):
    by_id = {}
    run_ids = set()
    for row in rows:
        request_id = row.get("request_id")
        if request_id not in expected:
            raise ValueError("unknown response request ID: {!r}".format(request_id))
        if request_id in by_id:
            raise ValueError("duplicate response request ID: " + request_id)
        request = expected[request_id]
        if row.get("status") != "complete":
            raise ValueError("incomplete/failed response: " + request_id)
        if row.get("request") != request:
            raise ValueError("saved request differs from frozen plan: " + request_id)
        metadata = row.get("metadata")
        if metadata != request["metadata"]:
            raise ValueError("response metadata differs from frozen request")
        task = tasks.get(typed_key(metadata.get("task_key")))
        if not task or metadata.get("role") != "development" or task.get("role") != "development":
            raise ValueError("non-development response refused")
        if request["messages"][-1].get("content") != task["prompt"]:
            raise ValueError("response task prompt mismatch")
        response = row.get("response")
        if not isinstance(response, str):
            raise ValueError("response must be text")
        run_ids.add(record_run_id(row))
        for field in ("prompt_tokens", "output_tokens"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError("invalid token accounting")
        if row.get("finish_reason") not in ("eos", "length", "unknown"):
            raise ValueError("invalid finish reason")
        if row.get("truncated") != (row["finish_reason"] == "length"):
            raise ValueError("inconsistent truncation flag")
        by_id[request_id] = row
    if set(by_id) != set(expected):
        raise ValueError("missing {} planned responses; this scorer requires complete paired data".format(
            len(set(expected) - set(by_id))))
    if len(run_ids) != 1:
        raise ValueError("responses belong to different runs")
    return by_id, next(iter(run_ids))


def score_rows(rows, tasks, evaluator):
    scored = []
    for row in rows:
        metadata = row["metadata"]
        task = tasks[typed_key(metadata["task_key"])]
        inp = evaluator.InputExample(key=task["source_key"],
                                     instruction_id_list=task["instruction_id_list"],
                                     prompt=task["prompt"], kwargs=task["kwargs"])
        response_map = {task["prompt"]: row["response"]}
        strict = evaluator.test_instruction_following_strict(inp, response_map)
        loose = evaluator.test_instruction_following_loose(inp, response_map)
        flags = {}
        for name, result in (("strict", strict), ("loose", loose)):
            values = list(result.follow_instruction_list)
            if len(values) != len(task["instruction_id_list"]) or any(type(v) is not bool for v in values):
                raise ValueError("official evaluator returned unexpected instruction flags")
            flags[name] = {"prompt_success": bool(result.follow_all_instructions),
                           "instruction_success": values}
        scored.append({"request_id": row["request_id"], "task_key": task["source_key"],
                       "role": "development", "variant": metadata["variant"],
                       "instruction_id_list": task["instruction_id_list"],
                       "response": row["response"],
                       "strict": flags["strict"], "loose": flags["loose"],
                       "prompt_tokens": row["prompt_tokens"], "output_tokens": row["output_tokens"],
                       "finish_reason": row["finish_reason"], "truncated": row["truncated"]})
    return scored


def summarize(scored):
    metrics = {}
    paired = defaultdict(dict)
    for row in scored:
        paired[typed_key(row["task_key"])][row["variant"]] = row
    for variant in VARIANTS:
        chosen = [row for row in scored if row["variant"] == variant]
        metric = {"tasks": len(chosen), "prompt_tokens": sum(row["prompt_tokens"] for row in chosen),
                  "output_tokens": sum(row["output_tokens"] for row in chosen),
                  "truncated_requests": sum(row["truncated"] for row in chosen),
                  "finish_reason_counts": dict(Counter(row["finish_reason"] for row in chosen))}
        for name in ("strict", "loose"):
            prompt_successes = sum(row[name]["prompt_success"] for row in chosen)
            instruction_successes = sum(sum(row[name]["instruction_success"]) for row in chosen)
            instruction_count = sum(len(row[name]["instruction_success"]) for row in chosen)
            metric[name] = {"prompt_successes": prompt_successes,
                            "prompt_accuracy": prompt_successes / len(chosen),
                            "instruction_successes": instruction_successes,
                            "instruction_count": instruction_count,
                            "instruction_accuracy": instruction_successes / instruction_count}
        metrics[variant] = metric
    paired_rows = []
    paired_summary = {}
    for key, variants in paired.items():
        base, skill = (variants[v] for v in VARIANTS)
        out = {"task_key": base["task_key"]}
        for name in ("strict", "loose"):
            a, b = base[name]["prompt_success"], skill[name]["prompt_success"]
            out[name] = {"no_skill": a, "initial_skill": b,
                         "prompt_delta": int(b) - int(a),
                         "instruction_deltas": [int(y) - int(x) for x, y in zip(
                             base[name]["instruction_success"], skill[name]["instruction_success"])]}
        paired_rows.append(out)
    for name in ("strict", "loose"):
        paired_summary[name] = {"pairs": len(paired_rows),
                                "improved": sum(r[name]["prompt_delta"] > 0 for r in paired_rows),
                                "regressed": sum(r[name]["prompt_delta"] < 0 for r in paired_rows),
                                "both_pass": sum(r[name]["no_skill"] and r[name]["initial_skill"] for r in paired_rows),
                                "both_fail": sum(not r[name]["no_skill"] and not r[name]["initial_skill"] for r in paired_rows),
                                "prompt_accuracy_delta": sum(r[name]["prompt_delta"] for r in paired_rows) / len(paired_rows)}
    return metrics, paired_rows, paired_summary


def runtime_summary(rows, response_path, run_id):
    manifest_path = Path(str(response_path) + ".manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if record_run_id(manifest) != run_id or manifest.get("status") != "complete":
            raise ValueError("response manifest run ID or status mismatch")
        sessions = manifest["sessions"]
        return {"source": str(manifest_path),
                "inference_batch_seconds": sum(b["duration_s"] for s in sessions for b in s["batches"]),
                "recorded_physical_batches": sum(len(s["batches"]) for s in sessions),
                "physical_generated_requests": sum(s["physical_generated_requests"] for s in sessions),
                "physical_prompt_tokens": sum(s["physical_prompt_tokens"] for s in sessions),
                "physical_output_tokens": sum(s["physical_output_tokens"] for s in sessions),
                "total_session_elapsed_s": manifest["total_session_elapsed_s"],
                "peak_allocated_bytes": max(s.get("peak_allocated_bytes", 0) for s in sessions),
                "peak_reserved_bytes": max(s.get("peak_reserved_bytes", 0) for s in sessions),
                "interrupted_batches_with_unknown_cost": manifest.get("interrupted_batches", []),
                "includes_recomputed_resume_batches": True,
                "variant_time_attribution": "Not identifiable from shared batches; only global time reported"}
    batches = {canonical(row["batch"]): row["batch"] for row in rows}
    return {"source": "unique batch records visible in response rows",
            "inference_batch_seconds_lower_bound": sum(b["duration_s"] for b in batches.values()),
            "observed_unique_batch_records": len(batches),
            "includes_recomputed_resume_batches": False,
            "limitation": "Missing manifest; failed or entirely recomputed batches may be absent"}


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/ifeval")
    args = parser.parse_args()
    verify_vendor(args.vendor)
    tasks, expected, _ = load_frozen_plan(args.split, args.vendor)
    rows = read_jsonl(args.responses)
    _, run_id = validate_responses(rows, expected, tasks)
    timing = runtime_summary(rows, args.responses, run_id)
    evaluator = load_official_evaluator(args.vendor)
    scored = score_rows(rows, tasks, evaluator)
    metrics, paired, pair_summary = summarize(scored)
    dependencies = {}
    for name in ("langdetect", "nltk", "absl-py", "immutabledict"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    summary = {"schema_version": "ifeval_development_scores_v1", "status": "complete",
               "created_at": datetime.now(timezone.utc).isoformat(),
               "split": "development", "langdetect_seed": experiment_seed("langdetect"),
               "python": platform.python_version(), "dependencies": dependencies,
               "variants": metrics, "paired_initial_skill_minus_no_skill": pair_summary,
               "runtime": timing}
    cases_bytes = b"".join(canonical(row) + b"\n" for row in scored)
    paired_bytes = b"".join(canonical(row) + b"\n" for row in paired)
    atomic_write(args.out / "per_case.jsonl", cases_bytes)
    atomic_write(args.out / "paired_outcomes.jsonl", paired_bytes)
    atomic_write(args.out / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2,
                                                     allow_nan=False).encode("utf-8") + b"\n")
    print(json.dumps({"status": "complete", "variants": metrics,
                      "paired": pair_summary, "output": str(args.out.resolve())},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
