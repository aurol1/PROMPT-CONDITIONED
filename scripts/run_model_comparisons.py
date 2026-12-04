"""Compare constraint compilation, baselines and ablations across models on IFEval and IFBench."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "src"))

import constraint_composition as composition
import historical_skill_cards as history
import score_ifbench as ifbench
import run_transformers_requests as gpu
from analyze_scoped_skill_followup import cluster_key, clustered_bootstrap, require
from experiment_settings import experiment_seed
from real_rsi.constraint_compile import BRIEF, extract_clauses, render_messages
from run_constraint_compile import (BATCH_SIZE, SOLVER_CAP, TOKEN_CAP,
                                    runtime_config, select_tasks)
from run_scoped_skill_followup import config_matches, make_request, score_one
from score_ifeval import atomic_write, load_official_evaluator, read_jsonl, verify_vendor

ARCHIVE = Path(os.environ.get("PCC_LLAMA_REFERENCE", ROOT / "runs/table1")).expanduser()
VENDOR = ROOT / "vendor/ifeval"
MODELS = json.loads((ROOT / "configs/model_checkpoints.json").read_bytes())
MODEL_ENV = {"llama": "LLAMA_MODEL", "qwen": "QWEN7B_MODEL", "qwen3b": "QWEN3B_MODEL"}
MATRIX_ARMS = ("compiled", "incumbent", "brief", "full", "simple")
ABLATIONS = ("cap1", "user-list", "prefix")
STAGES = {
    "llama-controls": ("llama", "ifeval", ("full", "simple")),
    "qwen-replication": ("qwen", "ifeval", ("compiled", "incumbent")),
    "qwen-controls": ("qwen", "ifeval", ("full", "simple")),
    "ifbench": ("llama", "ifbench", ("compiled", "simple")),
    "qwen-brief": ("qwen", "ifeval", ("brief",)),
    "qwen3b-matrix": ("qwen3b", "ifeval", MATRIX_ARMS),
}
IFBENCH_BASE = {"llama": "ifbench", "qwen": "qwen-ifbench", "qwen3b": "qwen3b-ifbench"}
for name in MODELS:
    if name != "llama":
        STAGES[name + "-ifbench"] = (name, "ifbench", ("compiled", "simple"))
    for arm in ABLATIONS + ("historical",):
        STAGES[name + "-" + arm] = (name, "ifeval", (arm,))
    STAGES[name + "-switch"] = (name, "switch", history.PROBE_ARMS)
    STAGES[name + "-ifbench-incumbent"] = (name, "ifbench", ("incumbent",))
    STAGES[name + "-load7"] = (name, "load7", ("compiled", "cap7", "incumbent"))
CORE = ("llama-controls", "qwen-replication")
GROUPS = {"core": CORE, "matrix": CORE + ("qwen-controls", "qwen-brief", "qwen3b-matrix"),
          "transfer": tuple(IFBENCH_BASE.values()),
          "transfer-incumbent": tuple(name + "-ifbench-incumbent" for name in MODELS),
          "load7": tuple(name + "-load7" for name in MODELS)}
GROUPS["all"] = (GROUPS["matrix"] + GROUPS["transfer"] + GROUPS["transfer-incumbent"]
                 + tuple(name + "-" + arm for name in MODELS for arm in ABLATIONS + ("historical", "switch"))
                 + GROUPS["load7"])
REFERENCE = {"llama": "archive", "qwen": "qwen-replication", "qwen3b": "qwen3b-matrix"}
KEYWORDS = re.compile(
    r"\b(?:must|should|please|ensure|make sure|need to|do not|don't|never|avoid|without|"
    r"include|contain|use|write|return|start|end|finish|only|exactly|at least|at most|"
    r"less than|more than)\b", re.IGNORECASE)
SENTENCE_BREAK = re.compile(r"[\r\n]+|(?<=[.!?])\s+")
LIST_HEADER = (BRIEF + "\n\nHard constraints copied from the user request. "
               "Satisfy each copied constraint exactly. "
               "Do not mention, number, quote, or restate this list in the answer:\n")


def read_json(path):
    return json.loads(path.read_bytes())


def jsonl_bytes(rows):
    return b"".join(gpu.canonical_bytes(row) + b"\n" for row in rows)


def freeze(path, data):
    if path.exists():
        require(path.read_bytes() == data, "existing file differs from frozen inputs: " + str(path))
    else:
        atomic_write(path, data)


def messages_and_count(arm, prompt):
    if arm in ("compiled", "incumbent", "brief"):
        count = len(extract_clauses(prompt)) if arm == "compiled" else None
        return render_messages(arm, prompt), count
    if arm in ("historical", "initial"):
        return history.messages(arm, prompt)
    if arm in ABLATIONS:
        items = [clause["text"] for clause in extract_clauses(prompt)]
        if arm == "cap1":
            items = items[:1]
        elif arm == "user-list" and items:
            listing = LIST_HEADER[len(BRIEF) + 2:] + "\n".join("- " + item for item in items)
            return [{"role": "system", "content": BRIEF},
                    {"role": "user", "content": listing + "\n\n" + prompt}], len(items)
        elif arm == "prefix":
            # Match each bullet's whitespace word count, consuming the prompt from the start.
            words = prompt.split()
            sizes = [len(item.split()) for item in items]
            require(sum(sizes) <= len(words), "prefix word budget exceeds this prompt")
            items = []
            start = 0
            for size in sizes:
                items.append(" ".join(words[start:start + size]))
                start += size
    elif arm == "cap7":
        items = composition.distinct_clauses(prompt)[:7]
    elif arm == "full":
        items = [prompt]
    elif arm == "simple":
        sentences = (part.strip() for part in SENTENCE_BREAK.split(prompt))
        items = [part for part in sentences if KEYWORDS.search(part)]
    else:
        raise ValueError("unknown condition: " + arm)
    system = LIST_HEADER + "\n".join("- " + part for part in items) if items else BRIEF
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}], len(items)


def get_tasks(benchmark, args):
    if benchmark == "load7":
        verify_vendor(VENDOR)
        return composition.tasks()
    if benchmark == "switch":
        return history.probe_tasks()
    if benchmark == "ifbench":
        return ifbench.select_panel(args.ifbench_root)
    verify_vendor(VENDOR)
    return select_tasks(ROOT / "configs/ifeval_split", "reserve")


def prepare(stage, tasks, directory):
    model, benchmark, arms = STAGES[stage]
    requests = []
    for task in tasks:
        for arm in arms:
            messages, count = messages_and_count(arm, task["prompt"])
            if arm in ABLATIONS and messages == render_messages("compiled", task["prompt"]):
                continue  # Score these exact inputs with the saved same-model compiled response.
            meta = {"model": model, "benchmark": benchmark, "task_key": task["key"],
                    "condition": arm, "body_items": count}
            rid = "{}-{}-{}".format(stage, task["key"], arm)
            requests.append(make_request(rid, messages, SOLVER_CAP, meta))
    random.Random(experiment_seed("compile_request_order")).shuffle(requests)
    freeze(directory / "panel.jsonl", jsonl_bytes(tasks))
    freeze(directory / "requests.jsonl", jsonl_bytes(requests))
    print("{}: {} prompts, {} requests in {}".format(stage, len(tasks), len(requests), directory),
          flush=True)
    return requests


def archive_backend():
    manifest = ARCHIVE / "backend/manifest.json"
    require(manifest.is_file(), "Llama stages reuse the reserve run from run_constraint_compile.py; "
            "set PCC_LLAMA_REFERENCE to its output directory (looked in " + str(ARCHIVE) + ")")
    return read_json(manifest)


def tokenizer_preflight(stage, tasks, requests, directory):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    model, benchmark, _ = STAGES[stage]
    checkpoint = MODELS[model]
    default_dir = ROOT / "models" / checkpoint["repository"].split("/")[-1]
    path = Path(os.environ.get(MODEL_ENV[model], default_dir)).expanduser().resolve()
    require(path.is_dir(), "set " + MODEL_ENV[model] + " to the local " + checkpoint["repository"]
            + " checkpoint directory (looked in " + str(path) + ")")
    config = AutoConfig.from_pretrained(str(path), local_files_only=True)
    expected = {"llama": ("llama", 4096, 32), "qwen": ("qwen2", 3584, 28),
                "qwen3b": ("qwen2", 2048, 36)}
    require((config.model_type, config.hidden_size, config.num_hidden_layers) == expected[model],
            "unexpected model architecture for " + checkpoint["repository"])
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, padding_side="left")
    require(bool(tok.chat_template), "missing native chat template")
    markers = [{"role": "system", "content": "SystemMarker329"}, {"role": "user", "content": "UserMarker452"}]
    rendered = tok.apply_chat_template(markers, tokenize=False, add_generation_prompt=True)
    require(all(rendered.count(m["content"]) == 1 for m in markers) and
            rendered.index(markers[0]["content"]) < rendered.index(markers[1]["content"]),
            "native template lost or reordered a message")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    generation = GenerationConfig.from_pretrained(str(path), local_files_only=True)
    eos = generation.eos_token_id
    eos_ids = sorted(eos if isinstance(eos, list) else [eos if eos is not None else tok.eos_token_id])
    require(tok.pad_token_id is not None and all(isinstance(i, int) for i in eos_ids),
            "invalid generation stop or padding tokens")
    if model == "llama":
        old = archive_backend()
        require(tok.chat_template == old["tokenizer"]["chat_template"]
                and eos_ids == old["effective_generation"]["eos_token_ids"]
                and tok.pad_token_id == old["tokenizer"]["pad_token_id"],
                "Llama chat template, EOS or padding differs from archive")
        if benchmark == "ifeval":
            for row in read_jsonl(ARCHIVE / "responses.jsonl"):
                rendered = tok.apply_chat_template(row["request"]["messages"], tokenize=False,
                                                   add_generation_prompt=True)
                require(rendered == row["rendered_prompt"] and
                        tok.encode(rendered, add_special_tokens=False) == row["prompt_token_ids"],
                        "Llama chat rendering differs for " + row["request_id"])
    cap = min(TOKEN_CAP, config.max_position_embeddings)
    maxima = {}
    for req in requests:
        arm = req["metadata"]["condition"]
        ids = tok.apply_chat_template(req["messages"], tokenize=True, add_generation_prompt=True)
        gpu.check_token_limit(req["request_id"], len(ids), req["max_new_tokens"], cap)
        maxima[arm] = max(maxima.get(arm, 0), len(ids))
    if benchmark == "ifeval" and "full" not in maxima:
        for task in tasks:
            messages, _ = messages_and_count("full", task["prompt"])
            ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            gpu.check_token_limit(str(task["key"]), len(ids), SOLVER_CAP, cap)
            maxima["full"] = max(maxima.get("full", 0), len(ids))
    print("{}: longest inputs {} tokens (+{} output, limit {}).".format(
          stage, maxima, SOLVER_CAP, cap), flush=True)
    info = {"model": model, "resolved_path": str(path),
            "chat_template": tok.chat_template, "eos_token_ids": eos_ids,
            "max_input_tokens_by_condition": maxima}
    freeze(directory / "model.json", gpu.canonical_bytes(info))
    return path


def run_ifbench_scorer(args, directory, score=False):
    cmd = [args.ifbench_python, str(SCRIPTS / "score_ifbench.py"),
           "--root", str(args.ifbench_root.resolve()), "--panel", str(directory / "panel.jsonl")]
    if not score:
        subprocess.run(cmd, check=True)
        return
    with tempfile.NamedTemporaryFile(prefix="ifbench-strict-", suffix=".json", delete=False) as tmp:
        scores = Path(tmp.name)
    try:
        subprocess.run(cmd + ["--responses", str(directory / "responses.jsonl"),
                              "--scores", str(scores)], check=True)
        return {r["request_id"]: r for r in read_json(scores)}
    finally:
        scores.unlink()


def generate(stage, tasks, requests, directory, args):
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file() and read_json(manifest_path).get("status") == "complete":
        completed(stage, directory, requests)
        print(stage + ": all saved responses verified; skipping inference.", flush=True)
        return
    import fcntl

    _, benchmark, _ = STAGES[stage]
    with (directory / ".generation.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another generation process owns " + str(directory)) from None
        if benchmark == "ifbench":
            run_ifbench_scorer(args, directory)
        path = tokenizer_preflight(stage, tasks, requests, directory)
        subprocess.run([sys.executable, "-u", str(SCRIPTS / "run_transformers_requests.py"),
            "--model", str(path), "--input", str(directory / "requests.jsonl"),
            "--output", str(directory / "responses.jsonl"), "--manifest", str(manifest_path),
            "--batch-size", str(BATCH_SIZE), "--attention", "sdpa", "--device", "cuda:0",
            "--max-sequence-tokens", str(TOKEN_CAP)], check=True)


def completed(stage, directory, requests):
    model = STAGES[stage][0]
    require((directory / "manifest.json").is_file(), "missing generation for " + stage +
            "; run generate --stage " + stage + " with the same --out")
    manifest = read_json(directory / "manifest.json")
    identity = manifest["identity"]
    gpu.validate_resume(manifest, identity)
    require(manifest["status"] == "complete" and manifest["completed_requests"] == len(requests),
            "generation incomplete: " + stage)
    cfg = identity["config"]
    expected = dict(batch_size=BATCH_SIZE, attention="sdpa", dtype="float16", token_cap=TOKEN_CAP,
                    do_sample=False, num_beams=1)
    require(all(cfg[k] == v for k, v in expected.items()), "unexpected decoding settings: " + stage)
    info = read_json(directory / "model.json")
    tokenizer = identity["tokenizer"]
    same_template = info.get("chat_template") == tokenizer["chat_template"]
    require(info["model"] == model and info["resolved_path"] == identity["model"]["path"]
            and same_template and info["eos_token_ids"] == manifest["effective_generation"]["eos_token_ids"],
            "checkpoint, template or EOS differs from preflight: " + stage)
    if model == "llama":
        old = archive_backend()
        require(identity["model"]["files"] == old["identity"]["model"]["files"]
                and all(tokenizer[k] == old["tokenizer"][k] for k in
                        ("class", "chat_template", "padding_side", "eos_token_id", "pad_token_id")),
                "Llama checkpoint or tokenizer differs from the reference run")
        require(all(old["effective_generation"][k] == v for k, v in manifest["effective_generation"].items()),
                "Llama decoding settings differ from the reference run")
    rows, tail = gpu.load_responses(directory / "responses.jsonl", requests, gpu.record_run_id(manifest))
    require(tail is None and len(rows) == len(requests), "missing or uncommitted responses: " + stage)
    for req in requests:
        require(rows[req["request_id"]]["request"] == req, "embedded request differs: " + req["request_id"])
    return list(rows.values()), manifest


def scored_row(row, task, condition, count, score):
    flags = score["strict_instruction_success"]
    expected_flags = len(task["instruction_id_list"]) if "instruction_id_list" in task else 1
    require(len(flags) == expected_flags and all(type(v) is bool for v in flags)
            and type(score["strict_prompt_success"]) is bool and score["strict_prompt_success"] == all(flags),
            "invalid strict score: " + row["request_id"])
    return {"task_key": task["key"], "condition": condition, "request_id": row["request_id"],
            "body_items": count, "prompt_tokens": row["prompt_tokens"],
            "strict_prompt_success": score["strict_prompt_success"], "strict_instruction_success": flags}


def archive_scores(tasks, evaluator):
    run = read_json(ARCHIVE / "run_manifest.json")
    freeze = read_json(ARCHIVE / "execution_freeze.json")
    require(run["status"] == "complete" and run["role"] == freeze["role"] == "reserve"
            and config_matches(freeze["runtime"], runtime_config()),
            "Llama reference split or compilation settings differ")
    recorded = {r["request_id"]: r for r in read_jsonl(ARCHIVE / "scored.jsonl")}
    task_map = {task["key"]: task for task in tasks}
    backend = archive_backend()
    scores = []
    for row in read_jsonl(ARCHIVE / "responses.jsonl"):
        req = row["experiment_request"]
        meta = req["metadata"]
        task, arm = task_map[meta["task_key"]], meta["condition"]
        messages, count = messages_and_count(arm, task["prompt"])
        require(gpu.record_run_id(row) == gpu.record_run_id(backend) and req["messages"] == messages
                and req == row["request"] and req["request_id"] == row["request_id"]
                and req["max_new_tokens"] == SOLVER_CAP and req["seed"] == experiment_seed("generation"),
                "archive request mismatch")
        score = score_one(evaluator, task, row["response"])
        item = scored_row(row, task, arm, count, score)
        old = recorded.pop(row["request_id"])
        require(all(item[k] == old[k] for k in ("task_key", "condition", "strict_prompt_success",
                                                 "strict_instruction_success")),
                "official replay differs from archive: " + row["request_id"])
        scores.append(item)
    cells = {(t["key"], arm) for t in tasks for arm in ("compiled", "incumbent", "brief")}
    require(not recorded and len(scores) == len(cells)
            and {(r["task_key"], r["condition"]) for r in scores} == cells,
            "incomplete Llama reference panel")
    return scores


def score_generated(stage, tasks, requests, directory, args, evaluator):
    rows, manifest = completed(stage, directory, requests)
    task_map = {task["key"]: task for task in tasks}
    benchmark = STAGES[stage][1]
    external = run_ifbench_scorer(args, directory, score=True) if benchmark == "ifbench" else None
    scores = []
    for row in rows:
        meta = row["request"]["metadata"]
        task = task_map[meta["task_key"]]
        if benchmark == "switch":
            score = history.count_answer(task, row["response"])
        elif external is not None:
            score = external[row["request_id"]]
        else:
            score = score_one(evaluator, task, row["response"])
        item = scored_row(row, task, meta["condition"], meta["body_items"], score)
        if benchmark == "switch":
            item["observed_count"] = score["observed"]
        scores.append(item)
    return scores, manifest


def paired_result(keys, by_arm, control, clusters, left="compiled"):
    if not keys:
        return {"tasks": 0, "difference_pp": None, "ci95_pp": None}
    pairs = [{"cluster": clusters[k], left: by_arm[left][k]["strict_prompt_success"],
              control: by_arm[control][k]["strict_prompt_success"]} for k in keys]
    result = clustered_bootstrap(pairs, left, control)
    return {"tasks": len(keys), "clusters": result["clusters"],
            left + "_pass": sum(p[left] for p in pairs), "control_pass": sum(p[control] for p in pairs),
            "difference_pp": 100 * result["difference"], "ci95_pp": [100 * x for x in result["interval_95"]],
            "improved": result["improved"], "regressed": result["regressed"],
            "unchanged": result["unchanged"], "bootstrap_seed": result["bootstrap_seed"],
            "bootstrap_repetitions": result["bootstrap_repetitions"]}


def summarize(stage, tasks, scores, directory, sources):
    model, benchmark = ("llama", "ifeval") if stage == "archive" else STAGES[stage][:2]
    if benchmark == "switch":
        report = history.probe_report(tasks, scores)
        report.update(stage=stage, model=MODELS[model]["repository"], benchmark=benchmark, sources=sources)
        atomic_write(directory / "scored.jsonl", jsonl_bytes(scores))
        gpu.atomic_json(directory / "report.json", report)
        print(stage + ": paired switch counts " + str(report["conditions"]), flush=True)
        return
    keys = [task["key"] for task in tasks]
    if benchmark == "ifbench":
        clusters = ifbench.template_clusters(tasks)
        cluster_definition = "shared official instruction ID, including transitive overlaps"
    elif benchmark == "load7":
        clusters = {t["key"]: t["topic"] for t in tasks}
        cluster_definition = "one complete seven-requirement topic"
    else:
        clusters = {t["key"]: cluster_key(t) for t in tasks}
        cluster_definition = "full instruction IDs paired with kwargs"
    if benchmark == "ifeval":
        require(len(set(clusters.values())) == 85, "IFEval reserve cluster count changed")
    available = {row["condition"] for row in scores}
    controls = [arm for arm in ("simple", "full", "incumbent", "brief", "historical", "cap7") + ABLATIONS
                if arm in available]
    require(available == set(controls) | {"compiled"}, "missing compiled reference or unknown condition")
    by_arm = {arm: {} for arm in ["compiled"] + controls}
    for row in scores:
        dest = by_arm[row["condition"]]
        require(row["task_key"] not in dest, "duplicate scored prompt/condition")
        dest[row["task_key"]] = row
    arms = {}
    for arm, rows in by_arm.items():
        require(rows.keys() == set(keys), "unpaired or missing results for " + arm)
        hits = sum(row["strict_prompt_success"] for row in rows.values())
        arms[arm] = {"passed": hits, "tasks": len(keys), "strict_percent": 100 * hits / len(keys),
                     "nonempty_body": (sum(row["body_items"] > 0 for row in rows.values())
                                       if arm not in ("brief", "incumbent") else None),
                     "median_input_tokens": statistics.median(r["prompt_tokens"] for r in rows.values())}
    comparisons = {}
    for control in controls:
        full = paired_result(keys, by_arm, control, clusters)
        entry = {"all": full}
        if control in ("full", "simple"):
            common = [k for k in keys if by_arm["compiled"][k]["body_items"] and by_arm[control][k]["body_items"]]
            entry["both_nonempty"] = paired_result(common, by_arm, control, clusters)
        if control in ABLATIONS:
            changed = [k for k in keys if "reused_compiled_request_id" not in by_arm[control][k]]
            entry["changed_inputs"] = paired_result(changed, by_arm, control, clusters)
            entry["identical_inputs_reused"] = len(keys) - len(changed)
        if benchmark == "ifeval" and control in ("simple", "incumbent"):
            entry["by_instruction_count"] = {}
            for category in (1, 2, 3):
                subset = [t["key"] for t in tasks if len(t["instruction_id_list"]) == category]
                entry["by_instruction_count"][str(category)] = paired_result(subset, by_arm, control, clusters)
        comparisons["compiled_minus_" + control] = entry
        print("{} C-{}: {}/{} vs {}/{}, {:+.2f} pp [{:.2f}, {:.2f}], +{}/-{}".format(
            stage, control, full["compiled_pass"], len(keys), full["control_pass"], len(keys),
            full["difference_pp"], *full["ci95_pp"], full["improved"], full["regressed"]), flush=True)
    if "historical" in by_arm:
        comparisons["historical_minus_incumbent"] = {
            "all": paired_result(keys, by_arm, "incumbent", clusters, left="historical")}
    report = {"stage": stage, "model": MODELS[model]["repository"], "benchmark": benchmark,
              "cluster_definition": cluster_definition,
              "sources": sources, "conditions": arms, "comparisons": comparisons}
    if benchmark == "load7":
        comparisons["cap7_minus_compiled"] = {"all": paired_result(keys, by_arm, "compiled", clusters, left="cap7")}
        report["position_checks"] = {
            arm: {"seventh_passed": sum(r["strict_instruction_success"][-1] for r in rows.values()),
                  "first_six_all_passed": sum(all(r["strict_instruction_success"][:6]) for r in rows.values())}
            for arm, rows in by_arm.items()}
    atomic_write(directory / "scored.jsonl", jsonl_bytes(scores))
    gpu.atomic_json(directory / "report.json", report)


def source_info(manifest):
    identity = manifest["identity"]
    return {"model_path": identity["model"]["path"],
            "runtime": manifest.get("runtime", identity.get("config"))}


def reference_for(stage):
    model, benchmark, arms = STAGES[stage]
    if benchmark == "ifbench" and arms == ("incumbent",):
        return IFBENCH_BASE[model]
    if benchmark == "ifeval" and "compiled" not in arms:
        return REFERENCE[model]
    return None


def add_reference(stage, tasks, args, evaluator, scores, manifest, sources):
    model, benchmark, arms = STAGES[stage]
    ref = reference_for(stage)
    if ref == "archive":
        records, base_manifest = archive_scores(tasks, evaluator), archive_backend()
    else:
        base = args.out / ref
        reqs = prepare(ref, tasks, base)
        records, base_manifest = score_generated(ref, tasks, reqs, base, args, evaluator)
        require(all(manifest["identity"][k] == base_manifest["identity"][k] for k in ("model", "tokenizer"))
                and manifest["effective_generation"] == base_manifest["effective_generation"],
                "reference and new run used different checkpoints, templates or decoding settings")
    sources[ref] = source_info(base_manifest)
    needed = {"compiled", "simple"} if benchmark == "ifbench" else {"compiled", "incumbent"}
    if stage == "llama-controls":
        needed.add("brief")
    if arms[0] in ABLATIONS:
        needed = {"compiled"}
    selected = [row for row in records if row["condition"] in needed]
    require(len(selected) == len(tasks) * len(needed), "missing reference rows for " + model)
    scores.extend(selected)
    if arms[0] in ABLATIONS:
        compiled = {row["task_key"]: row for row in selected}
        for task in tasks:
            messages, count = messages_and_count(arms[0], task["prompt"])
            if messages == render_messages("compiled", task["prompt"]):
                row = compiled[task["key"]]
                scores.append(dict(row, condition=arms[0], body_items=count,
                                   reused_compiled_request_id=row["request_id"]))


def matrix_table(out):
    stages = {"llama": ("llama-controls",), "qwen": ("qwen-controls", "qwen-brief"),
              "qwen3b": ("qwen3b-matrix",)}
    lines = ["model\tcondition\tpassed\ttasks\tC_minus_control_pp\tci_low_pp\tci_high_pp\timproved\tregressed"]
    for model, names in stages.items():
        arms, comparisons = {}, {}
        for stage in names:
            report = read_json(out / stage / "report.json")
            require(report["stage"] == stage and report["benchmark"] == "ifeval"
                    and report["model"] in (MODELS[model]["repository"], report["sources"][stage]["model_path"]),
                    "wrong matrix stage")
            for arm, stats in report["conditions"].items():
                require(arm not in arms or arms[arm] == stats, "inconsistent shared arm: " + arm)
                arms[arm] = stats
            comparisons.update(report["comparisons"])
        for arm in MATRIX_ARMS:
            stats = arms[arm]
            fields = [model, arm, stats["passed"], stats["tasks"]]
            if arm == "compiled":
                fields.extend([""] * 5)
            else:
                diff = comparisons["compiled_minus_" + arm]["all"]
                fields.extend([diff["difference_pp"], *diff["ci95_pp"], diff["improved"], diff["regressed"]])
            lines.append("\t".join(map(str, fields)))
    atomic_write(out / "matrix.tsv", ("\n".join(lines) + "\n").encode("utf-8"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "preflight", "run", "generate", "score", "archive",
                                      "history-archive", "compiler-audit"))
    p.add_argument("--stage", nargs="+", choices=tuple(GROUPS) + tuple(STAGES), default=["core"])
    p.add_argument("--out", type=Path, default=ROOT / "runs/model_comparisons")
    p.add_argument("--ifbench-root", type=Path, default=ROOT / "vendor/IFBench", help="official IFBench checkout")
    p.add_argument("--ifbench-python", help="Python >=3.10 with IFBench dependencies (default: checkout .venv)")
    args = p.parse_args(argv)
    args.out = args.out.resolve()
    stages = list(dict.fromkeys(s for group in args.stage for s in GROUPS.get(group, (group,))))
    if args.ifbench_python is None:
        local_scorer = args.ifbench_root / ".venv/bin/python"
        args.ifbench_python = str(local_scorer) if local_scorer.is_file() else sys.executable
    if args.action == "compiler-audit":
        if args.stage != ["core"]:
            p.error("compiler-audit uses the original reserve and fixed diagnostic inputs")
        report = composition.compiler_audit(get_tasks("ifeval", args))
        composition.verify_compatibility(composition.tasks(), load_official_evaluator(VENDOR))
        gpu.atomic_json(args.out / "compiler-audit/report.json", report)
        print("Compiler audit: {} reserve prompts, two conflict orders, {} compatible seven-clause tasks.".format(
            report["reserve_tasks"], report["seven_clause_tasks"]))
        return
    if args.action == "history-archive":
        if args.stage != ["core"]:
            p.error("history-archive uses the original historical confirmation panel")
        verify_vendor(VENDOR)
        tasks = read_jsonl(VENDOR / "data/input_data.jsonl")
        report = history.archived_case_report(tasks, load_official_evaluator(VENDOR))
        gpu.atomic_json(args.out / "history-archive/report.json", report)
        print("Same-system case groups: {groups_with_both_requirements}, tasks: {selected_tasks} "
              "of {eligible_with_card} eligible. ".format(**report) + str(report["conditions"]))
        return
    if args.action == "archive":
        if args.stage != ["core"]:
            p.error("archive replays only the original Llama reserve")
        tasks = get_tasks("ifeval", args)
        scores = archive_scores(tasks, load_official_evaluator(VENDOR))
        summarize("archive", tasks, scores, args.out / "archive", {"archive": source_info(archive_backend())})
        return
    for stage in stages:
        directory = args.out / stage
        _, benchmark, arms = STAGES[stage]
        tasks = get_tasks(benchmark, args)
        if benchmark == "ifeval" and "historical" in arms:
            history.verify_reserve(tasks)
        requests = prepare(stage, tasks, directory)
        if args.action == "prepare":
            continue
        if args.action == "preflight":
            if benchmark == "ifbench":
                run_ifbench_scorer(args, directory)
            elif benchmark in ("ifeval", "load7"):
                evaluator = load_official_evaluator(VENDOR)
                if benchmark == "load7":
                    composition.verify_compatibility(tasks, evaluator)
            tokenizer_preflight(stage, tasks, requests, directory)
            continue
        ref = reference_for(stage)
        if ref not in (None, "archive") and args.action in ("run", "score"):
            other = args.out / ref / "manifest.json"
            require(other.is_file() and read_json(other).get("status") == "complete",
                    "finish " + ref + " under the same --out before scoring " + stage)
        if args.action in ("run", "generate"):
            generate(stage, tasks, requests, directory, args)
            if args.action == "generate":
                continue
        evaluator = load_official_evaluator(VENDOR) if benchmark in ("ifeval", "load7") else None
        scores, manifest = score_generated(stage, tasks, requests, directory, args, evaluator)
        sources = {stage: source_info(manifest)}
        if ref:
            add_reference(stage, tasks, args, evaluator, scores, manifest, sources)
        if "historical" in arms:
            sources["historical_library"] = "configs/frozen_cards.json"
        summarize(stage, tasks, scores, directory, sources)
    if set(GROUPS["matrix"]).issubset(stages) and args.action in ("run", "score"):
        matrix_table(args.out)


if __name__ == "__main__":
    main()
