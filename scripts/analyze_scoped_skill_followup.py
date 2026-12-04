"""Replay scoped-card selection and compute paired confirmation outcomes."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_ifeval import typed_key
from run_scoped_skill_followup import (FAMILIES, SCOPES, VARIANTS, TOKEN_CAP,
                                       runtime_config, load_design, config_matches,
                                       scoped_initial_library, parse_card_response,
                                       render_solver_messages, incumbent_library,
                                       read_jsonl)
from real_rsi import SkillLibrary, SkillModule
from experiment_settings import experiment_seed


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def task_index():
    return {typed_key(row["key"]): row for row in read_jsonl(
        ROOT / "vendor/ifeval/data/input_data.jsonl")}


def cluster_key(task):
    """Canonical full instruction template, including complete kwargs."""
    pairs = sorted(zip(task["instruction_id_list"], task["kwargs"]), key=canonical)
    return canonical(pairs)


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * q
    lo, hi = int(position), min(int(position) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def clustered_bootstrap(rows, left, right, repetitions=10000, seed=None):
    if seed is None:
        seed = experiment_seed("cluster_resampling")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cluster"]].append(int(row[left]) - int(row[right]))
    keys = sorted(grouped)
    observed = sum(sum(values) for values in grouped.values()) / sum(len(v) for v in grouped.values())
    rng = random.Random(seed)
    draws = []
    for _ in range(repetitions):
        sampled = [rng.choice(keys) for _ in keys]
        values = [value for key in sampled for value in grouped[key]]
        draws.append(sum(values) / len(values))
    return {"difference": observed, "interval_95": [quantile(draws, .025), quantile(draws, .975)],
            "clusters": len(keys), "tasks": sum(len(v) for v in grouped.values()),
            "improved": sum(v > 0 for values in grouped.values() for v in values),
            "regressed": sum(v < 0 for values in grouped.values() for v in values),
            "unchanged": sum(v == 0 for values in grouped.values() for v in values),
            "bootstrap_repetitions": repetitions, "bootstrap_seed": seed,
            "cluster_definition": "sorted instruction_id_list paired with canonical kwargs"}


def cluster_sign_flip(rows, left, right, repetitions=10000, seed=None):
    """Two-sided paired randomization over complete instruction-template clusters."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cluster"]].append(int(row[left]) - int(row[right]))
    keys = sorted(grouped)
    require(keys, "cluster sign-flip requires at least one paired task")
    require(isinstance(repetitions, int) and repetitions > 0,
            "cluster sign-flip repetitions must be a positive integer")
    totals = [sum(grouped[key]) for key in keys]
    denominator = sum(len(grouped[key]) for key in keys)
    observed = sum(totals) / denominator
    if seed is None:
        seed = experiment_seed("cluster_resampling")
    rng = random.Random(seed)
    if len(keys) <= 16:
        signs = range(1 << len(keys))
        draws = [sum((1 if mask & (1 << i) else -1) * totals[i]
                     for i in range(len(keys))) / denominator for mask in signs]
        mode = "exact"
    else:
        draws = []
        for _ in range(repetitions):
            draws.append(sum((1 if rng.getrandbits(1) else -1) * total
                             for total in totals) / denominator)
        mode = "monte_carlo"
    extreme = sum(abs(value) >= abs(observed) for value in draws)
    p_value = (extreme / len(draws)) if mode == "exact" else ((extreme + 1) / (len(draws) + 1))
    return {"difference": observed, "two_sided_p_value": p_value,
            "clusters": len(keys), "tasks": denominator, "sign_flip_mode": mode,
            "sign_flip_repetitions": len(draws), "sign_flip_seed": seed,
            "cluster_definition": "sorted instruction_id_list paired with canonical kwargs"}


def _editor_payload(row):
    messages = row["experiment_request"]["messages"]
    require(len(messages) == 2 and messages[1]["role"] == "user", "editor message shape mismatch")
    payload = json.loads(messages[1]["content"])
    require(isinstance(payload, dict), "editor payload must be an object")
    return payload


def verify_editor_leakage(rows):
    editor_rows = [r for r in rows if r["experiment_request"]["metadata"].get("stage") == "editor"]
    require(len(editor_rows) == 36, "expected exactly 36 editor requests")
    by_key = {}
    forbidden_names = {"task_key", "instruction_id_list", "kwargs", "reference_answers",
                       "scorer_feedback", "confirmation_outcomes"}
    for row in editor_rows:
        metadata = row["experiment_request"]["metadata"]
        payload = _editor_payload(row)
        require(not forbidden_names.intersection(payload), "forbidden benchmark field in editor payload")
        family = metadata["family"]
        require(family in FAMILIES and metadata["variant"] in VARIANTS and metadata["scope"] in SCOPES,
                "unknown editor family/variant/scope")
        examples = payload.get("historical_examples")
        require(isinstance(examples, list), "historical_examples missing")
        for example in examples:
            require(set(example) == {"prompt", "response", "outcome"}, "editor example schema differs")
            require(example["outcome"] == "MASKED" or isinstance(example["outcome"], bool),
                    "invalid editor outcome field")
            text = json.dumps(example, ensure_ascii=False)
            for name in forbidden_names:
                require(name not in text, "forbidden field name leaked into editor example")
        key = (metadata["variant"], metadata["scope"])
        if family == "label_masked_feedback":
            by_key.setdefault(key, {})["masked"] = examples
        else:
            by_key.setdefault(key, {})["historical"] = examples
    require(len(by_key) == len(VARIANTS) * len(SCOPES), "editor family coverage incomplete")
    for values in by_key.values():
        require("masked" in values and "historical" in values, "family pair missing")
        masked = [{k: x[k] for k in ("prompt", "response")} for x in values["masked"]]
        historical = [{k: x[k] for k in ("prompt", "response")} for x in values["historical"]]
        require(masked == historical, "label-masked editor context differs from historical editor")
    return {"editor_requests": len(editor_rows), "paired_contexts": len(by_key),
            "outcome_labels_masked": True}


def replay_editor_libraries(rows, runtime):
    """Check generated cards for the fixed size and literal leakage policy."""
    editors = [r for r in rows if r["experiment_request"]["metadata"].get("stage") == "editor"]
    states = {(family, variant): scoped_initial_library() for family in FAMILIES for variant in VARIANTS}
    # Card validation checks text from all historical examples, including later batches.
    forbidden = []
    for row in editors:
        payload = _editor_payload(row)
        forbidden.extend(x.get("prompt", "") for x in payload.get("historical_examples", []))
        forbidden.extend(x.get("response", "") for x in payload.get("historical_examples", []))
    for r in editors:
        request = r["experiment_request"]; meta = request["metadata"]
        key = (meta["family"], meta["variant"]); scope = meta["scope"]
        library = states[key]
        payload = _editor_payload(r)
        require(library.version < len(SCOPES) and scope == SCOPES[library.version],
                "editor scope is out of order")
        current = library.modules[library.version]
        require(payload["module_id"] == current.module_id and payload["current_card"] == current.text,
                "editor request differs from the current card")
        library = replace(library, sha256=payload["base_library_sha256"])
        parsed, rejection = parse_card_response(r["response"], library, scope, forbidden)
        states[key] = parsed
        if rejection is not None:
            expected = runtime["fallbacks"][scope]
            require(next(m.text for m in parsed.modules if m.module_id == scope) == expected,
                    "invalid card did not use the frozen fallback")
    return states


def library_from_record(value):
    return SkillLibrary(tuple(SkillModule(m["module_id"], m["text"])
                              for m in value["modules"]),
                        version=value.get("version", 0),
                        parent_sha256=value.get("parent_sha256"))


def verify_solver_rendering(rows, stage, tasks, libraries):
    """Re-render every solver request and compare the immutable prompt payload."""
    checked = 0
    for row in rows:
        request = row["experiment_request"]
        meta = request["metadata"]
        if meta.get("stage") not in ("calibration", "confirmation"):
            continue
        key = typed_key(meta.get("task_key"))
        require(key in tasks, "solver request references unknown task")
        prompt = tasks[key]["prompt"]
        require(request["messages"][1] == {"role": "user", "content": prompt},
                "solver user prompt differs from frozen task")
        expected_messages, expected_scopes = render_solver_messages(
            prompt, meta["condition"], libraries)
        require(request["messages"] == expected_messages,
                "solver system/user messages differ from frozen renderer")
        require(meta.get("routed_scopes", []) == list(expected_scopes),
                "solver routed scopes differ from frozen renderer")
        checked += 1
    require(checked > 0, "no solver requests were available for renderer replay")
    return {"solver_requests": checked, "renderer_replay": "passed"}


def verify_rows(rows, stage, tasks):
    require(rows, "run contains no responses")
    ids = [r["request_id"] for r in rows]
    require(len(ids) == len(set(ids)), "duplicate response request ID")
    stages = Counter(r["experiment_request"]["metadata"].get("stage") for r in rows)
    require(stages["editor"] == (36 if stage == "experiment1" else 0), "unexpected editor count")
    expected_solver = 384 if stage == "experiment1" else 896
    require(stages[stage == "experiment1" and "calibration" or "confirmation"] == expected_solver,
            "unexpected solver count")
    expected_conditions = ("incumbent", "guard_only", "label_masked_preserve_first",
                           "label_masked_operational", "historical_preserve_first",
                           "historical_operational") if stage == "experiment1" else (
                           "incumbent", "guard_only", "selected_label_masked_scoped",
                           "selected_historical_scoped")
    solver_rows = [r for r in rows if r["experiment_request"]["metadata"].get("stage") in
                   ("calibration", "confirmation")]
    condition_counts = Counter(r["experiment_request"]["metadata"].get("condition") for r in solver_rows)
    require(set(condition_counts) == set(expected_conditions), "unexpected solver condition set")
    per_condition_tasks = {}
    for condition in expected_conditions:
        keys = [typed_key(r["experiment_request"]["metadata"].get("task_key"))
                for r in solver_rows if r["experiment_request"]["metadata"].get("condition") == condition]
        require(len(keys) == len(set(keys)) == (64 if stage == "experiment1" else 224),
                "condition task pairing is incomplete or duplicated")
        per_condition_tasks[condition] = keys
    require(len({tuple(sorted(value)) for value in per_condition_tasks.values()}) == 1,
            "conditions do not share the same task panel")
    for row in rows:
        request = row["experiment_request"]
        require(row.get("status") == "complete" and row.get("request_id") == request["request_id"],
                "response/request identity mismatch")
        require(isinstance(row.get("response"), str), "response is not text")
        require(row.get("prompt_tokens", 0) + row.get("output_tokens", 0) <= TOKEN_CAP,
                "token cap exceeded")
    scored = read_jsonl(Path(rows[0]["_run_dir"]) / "scored.jsonl") if rows[0].get("_run_dir") else []
    require(len(scored) == expected_solver, "scored solver row count mismatch")
    solver_by_id = {r["request_id"]: r for r in solver_rows}
    require(set(r["request_id"] for r in scored) == set(solver_by_id),
            "scored/solver response bijection differs")
    for score in scored:
        raw = solver_by_id[score["request_id"]]
        metadata = raw["experiment_request"]["metadata"]
        require(all(score[k] == metadata[k] for k in ("task_key", "condition", "stage"))
                and score["routed_scopes"] == metadata.get("routed_scopes", []),
                "scored metadata differs from request")
        require(type(score["strict_prompt_success"]) is bool and
                type(score["loose_prompt_success"]) is bool,
                "scored prompt flags must be booleans")
    return stages, scored


def analyze_confirmation(run_dir, rows, tasks):
    scored = read_jsonl(Path(run_dir) / "scored.jsonl")
    require(len(scored) == 896, "confirmation score count mismatch")
    by_condition = defaultdict(dict)
    for row in scored:
        key = typed_key(row["task_key"])
        by_condition[row["condition"]][key] = row
    conditions = ("incumbent", "guard_only", "selected_label_masked_scoped", "selected_historical_scoped")
    require(all(len(by_condition[c]) == 224 for c in conditions), "confirmation condition is incomplete")
    pairs = []
    for key, incumbent in by_condition["incumbent"].items():
        task = tasks[key]
        pairs.append({"task_key": task["key"], "cluster": cluster_key(task),
                      "selected_historical_scoped": by_condition["selected_historical_scoped"][key]["strict_prompt_success"],
                      "incumbent": incumbent["strict_prompt_success"],
                      "selected_label_masked_scoped": by_condition["selected_label_masked_scoped"][key]["strict_prompt_success"],
                      "guard_only": by_condition["guard_only"][key]["strict_prompt_success"]})
    return {"conditions": {c: sum(bool(v["strict_prompt_success"]) for v in by_condition[c].values())
                            for c in conditions},
            "primary_historical_minus_incumbent": dict(
                clustered_bootstrap(pairs, "selected_historical_scoped", "incumbent"),
                **{"sign_flip": cluster_sign_flip(pairs, "selected_historical_scoped", "incumbent")}),
            "secondary_historical_minus_label_masked": clustered_bootstrap(pairs, "selected_historical_scoped", "selected_label_masked_scoped"),
            "secondary_historical_minus_guard": clustered_bootstrap(pairs, "selected_historical_scoped", "guard_only"),
            "pairs": pairs}


def analyze(run_dir, stage):
    run_dir = Path(run_dir).resolve()
    rows = read_jsonl(run_dir / "responses.jsonl")
    tasks = task_index()
    for row in rows:
        row["_run_dir"] = str(run_dir)
        raw_key = row["experiment_request"]["metadata"].get("task_key")
        if raw_key is not None:
            key = typed_key(raw_key)
            require(key in tasks, "unknown official task key")
    runtime = runtime_config()
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    require(manifest["stage"] == stage, "run stage differs from analysis stage")
    _, _, roles = load_design(run_dir / "plan_snapshot")
    role = "calibration" if stage == "experiment1" else "confirmation"
    expected_keys = {row["task_key"] for row in roles[role]}
    actual_keys = {row["experiment_request"]["metadata"]["task_key"] for row in rows
                   if row["experiment_request"]["metadata"]["stage"] == role}
    require(actual_keys == expected_keys, "solver task panel differs from the split")
    execution = json.loads((run_dir / "execution_freeze.json").read_bytes())
    require(config_matches(execution["runtime"], runtime), "runtime settings differ")
    stages, _ = verify_rows(rows, stage, tasks)
    editor_report = verify_editor_leakage(rows) if stage == "experiment1" else None
    if stage == "experiment1":
        generated = replay_editor_libraries(rows, runtime)
        solver_libraries = {"incumbent": incumbent_library(),
                            "guard_only": incumbent_library(),
                            "label_masked_preserve_first": generated[("label_masked_feedback", "preserve_first")],
                            "label_masked_operational": generated[("label_masked_feedback", "operational")],
                            "historical_preserve_first": generated[("historical_feedback", "preserve_first")],
                            "historical_operational": generated[("historical_feedback", "operational")]}
    else:
        freeze_path = run_dir / "freeze.json"
        require(freeze_path.is_file(), "confirmation freeze artifact missing")
        freeze_for_replay = json.loads(freeze_path.read_text(encoding="utf-8"))
        require(config_matches(freeze_for_replay["runtime_config"], runtime), "confirmation settings differ")
        frozen_libraries = {key: library_from_record(value)
                            for key, value in freeze_for_replay["libraries"].items()}
        solver_libraries = {"incumbent": frozen_libraries["incumbent"],
                            "guard_only": frozen_libraries["guard_only"],
                            "selected_label_masked_scoped": frozen_libraries[freeze_for_replay["selected"]["blind"]],
                            "selected_historical_scoped": frozen_libraries[freeze_for_replay["selected"]["learned"]]}
    renderer_report = verify_solver_rendering(rows, stage, tasks, solver_libraries)
    report = {"status": "checks_passed", "stage": stage, "responses": len(rows),
              "stage_counts": dict(stages), "editor": editor_report, "renderer": renderer_report}
    if stage == "experiment2":
        report["confirmation"] = analyze_confirmation(run_dir, rows, tasks)
    else:
        freeze_path = run_dir / "freeze.json"
        require(freeze_path.is_file(), "calibration freeze artifact missing")
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        require(config_matches(freeze["runtime_config"], runtime), "calibration settings differ")
        require(set(("incumbent", "guard_only", "label_masked_preserve_first",
                     "label_masked_operational", "historical_preserve_first",
                     "historical_operational")).issubset(freeze.get("libraries", {})),
                "freeze library set is incomplete")
        for name, library in solver_libraries.items():
            require(library_from_record(freeze["libraries"][name]) == library,
                    "selected calibration library differs from editor replay")
        report["calibration_gate"] = freeze.get("selected", {})
    output = run_dir / "independent_analysis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage", choices=("experiment1", "experiment2"), required=True)
    args = parser.parse_args()
    report = analyze(args.run, args.stage)
    print(json.dumps({k: report[k] for k in ("status", "stage", "responses", "stage_counts")}, indent=2))


if __name__ == "__main__":
    main()
