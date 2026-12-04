"""Train scoped skill cards on historical examples and evaluate the selected cards on IFEval."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from real_rsi import SkillLibrary, SkillModule, apply_edit, parse_edit
from experiment_settings import HASH_PLACEHOLDER, experiment_seed
from score_ifeval import load_official_evaluator, typed_key, verify_vendor


SCOPES = ("change_case", "combination", "detectable_content", "detectable_format",
          "keywords", "language", "length_constraints", "punctuation", "startend")
VARIANTS = ("preserve_first", "operational")
FAMILIES = ("label_masked_feedback", "historical_feedback")
EDITOR_CAP = 384
SOLVER_CAP = 1024
TOKEN_CAP = 4096
EXAMPLE_FIELD_CAP = 240
GUARD = ("Follow the user's request. Return the requested deliverable directly. "
         "Keep internal planning, checking, and revision out of the answer unless the user "
         "explicitly asks for them. Do not add an unrequested preface, alternative draft, "
         "or closing note.")

# Both editor families use the same fallback cards.
FALLBACKS = {
    "change_case": "Match requested capitalization and case exactly; preserve required content.",
    "combination": "Satisfy all requested constraints together and resolve conflicts before writing.",
    "detectable_content": "Include every explicitly requested content item without inventing replacements.",
    "detectable_format": "Use the requested format and keep extra headings or commentary out.",
    "keywords": "Include required words or phrases exactly while preserving the requested meaning.",
    "language": "Write entirely in the requested language and avoid unintended language mixing.",
    "length_constraints": "Respect all requested counts, limits, and sentence or word boundaries.",
    "punctuation": "Follow requested punctuation and symbol constraints throughout the final answer.",
    "startend": "Preserve required beginnings and endings exactly; emit no unrequested wrapper text.",
}

ROUTER_PATTERNS = {
    "change_case": (r"\b(?:capital|uppercase|lowercase|lower\s+case|upper\s+case|capitalized|case-sensitive|all\s+caps)\b",),
    "combination": (r"\b(?:repeat\s+(?:the\s+)?(?:request|prompt|instruction)|first\s+.*\s+then|two\s+(?:different\s+)?responses?|separate\s+them|each\s+of\s+the\s+following)\b",),
    "detectable_content": (r"\b(?:include|must\s+contain|contain|mention|describe|summari[sz]e|postscript|p\.p?\.s?\.?|placeholder|square\s+brackets?)\b",),
    "detectable_format": (r"\b(?:json|xml|markdown|bullet(?:ed)?|table|format(?:ted|ting)?|section\s+headings?|title|double\s+angular|wrapped|asterisk(?:s|ed)?)\b",),
    "keywords": (r"\b(?:keywords?|forbidden\s+words?|exact\s+phrase|verbatim|literal(?:ly)?|specific\s+words?|(?:include|contain|mention|use)\s+(?:the\s+)?(?:keyword|word|phrase)s?|must\s+use\s+(?:the\s+)?(?:word|phrase)|following\s+(?:keywords?|words?))\b",),
    "language": (r"\b(?:in\s+(?:english|chinese|french|german|spanish)|entirely\s+in\s+(?:english|chinese|french|german|spanish)|only\s+(?:english|chinese|french|german|spanish)|no\s+other\s+language|translate\s+(?:into|to))\b",),
    "length_constraints": (r"\b(?:(?:exactly|at\s+least|at\s+most|no\s+more\s+than|fewer\s+than|more\s+than)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:words?|sentences?|paragraphs?|characters?|items?|lines?|sections?|times?)|(?:word|sentence|paragraph|character|line)\s+(?:count|limit|length))\b",),
    "punctuation": (r"\b(?:without\s+(?:any\s+)?(?:commas?|periods?|semicolons?|punctuation)|no\s+commas?|do\s+not\s+use\s+(?:any\s+)?(?:commas?|periods?|semicolons?)|avoid\s+(?:using\s+)?punctuation|punctuation|semicolon|comma|period)\b",),
    "startend": (r"\b(?:begin(?:s|ning)?\s+with|start(?:s|ing)?\s+with|end(?:s|ing)?\s+with|at\s+the\s+(?:very\s+)?beginning|at\s+the\s+end|finish\s+(?:your\s+)?(?:response|answer|entire\s+response)|end\s+(?:your\s+)?(?:response|answer)|very\s+last\s+sentence|first\s+paragraph|wrap\s+(?:your|the)\s+(?:entire\s+)?(?:response|answer)|first\s+word|last\s+word|prefix|suffix)\b",),
}
COMPILED_ROUTER = {scope: tuple(re.compile(p, re.I) for p in pats)
                  for scope, pats in ROUTER_PATTERNS.items()}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def config_matches(saved, current):
    return all(key in saved and saved[key] == value
               for key, value in json.loads(canonical(current)).items())


def now():
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(canonical(row) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def mask_hash_fields(record):
    for key, value in record.items():
        if value is not None and (key == "sha256" or key.endswith("_sha256")):
            if isinstance(value, dict):
                record[key] = dict.fromkeys(value, HASH_PLACEHOLDER)
            else:
                record[key] = HASH_PLACEHOLDER
    return record


def save_split_snapshot(out, rows):
    snapshot = out / "plan_snapshot"
    snapshot.mkdir()
    # Use the smallest task key to identify each group of near-duplicate prompts.
    groups = {}
    for row in sorted(rows, key=lambda item: item["task_key"]):
        if "component_id" in row:
            groups.setdefault(row["component_id"], row["task_key"])
    with (snapshot / "split_manifest.jsonl").open("wb") as handle:
        for row in rows:
            record = mask_hash_fields(row.copy())
            if "component_id" in row:
                record["component_id"] = groups[row["component_id"]]
            handle.write(canonical(record) + b"\n")


def runtime_config():
    initial = SkillLibrary(tuple(SkillModule(scope, FALLBACKS[scope]) for scope in SCOPES))
    return {"schema": "scoped_skill_followup_runtime_v1", "guard": GUARD,
            "scope_order": list(SCOPES), "variants": list(VARIANTS),
            "families": list(FAMILIES), "editor_max_new_tokens": EDITOR_CAP,
            "solver_max_new_tokens": SOLVER_CAP, "token_cap": TOKEN_CAP,
            "example_field_max_characters": EXAMPLE_FIELD_CAP,
            "words_per_card_max": 20, "active_cards_max": 3,
            "hit_composition": "guard_plus_incumbent_plus_routed_scoped_cards",
            "request_order_seed": experiment_seed("skill_card_request_order"), "router_regex_flags": "IGNORECASE",
            "fallbacks": dict(FALLBACKS), "router_patterns": ROUTER_PATTERNS,
            "initial_library": initial.as_dict(),
            "editor_system": ("Edit one reusable natural-language skill card. Return only a JSON "
                              "object with exactly base_library_sha256, module_id, operation, "
                              "new_text, rationale; use operation replace. The new_text must be a single "
                              "sentence of at most twenty words with no numbers, quoted strings, URLs, "
                              "names, or copied example spans. Use a reusable constraint rule and keep "
                              "checks internal; never add extra answer commentary.")}


def load_design(plan_dir):
    plan_dir = Path(plan_dir).resolve()
    rows = read_jsonl(plan_dir / "split_manifest.jsonl")
    if len(rows) != 541 or len({typed_key(r["task_key"]) for r in rows}) != 541:
        raise ValueError("design split must contain 541 unique tasks")
    roles = defaultdict(list)
    for row in rows:
        roles[row["role"]].append(row)
    expected = {"historical_development": 151, "calibration": 64,
                "confirmation": 224, "reserve": 102}
    if {k: len(v) for k, v in roles.items()} != expected:
        raise ValueError("design role counts differ")
    official_keys = {typed_key(task["key"]) for task in read_jsonl(ROOT / "vendor/ifeval/data/input_data.jsonl")}
    if {typed_key(row["task_key"]) for row in rows} != official_keys:
        raise ValueError("split contains an unknown or missing official task")
    return plan_dir, rows, roles


def task_rows(plan_dir, role):
    _, split, roles = load_design(plan_dir)
    official = {typed_key(row["key"]): row for row in read_jsonl(
        ROOT / "vendor/ifeval/data/input_data.jsonl")}
    selected = {typed_key(r["task_key"]) for r in roles[role]}
    result = [official[key] for key in sorted(selected)]
    if len(result) != len(selected):
        raise ValueError("role contains unknown official task")
    return result


def scope_for_task(task):
    names = {value.split(":", 1)[0] for value in task["instruction_id_list"]}
    return next((scope for scope in SCOPES if scope in names), "detectable_content")


def route_scopes(prompt):
    if not isinstance(prompt, str):
        raise ValueError("router accepts only a string prompt")
    scores = {scope: sum(bool(pattern.search(prompt)) for pattern in patterns)
              for scope, patterns in COMPILED_ROUTER.items()}
    hits = [scope for scope in SCOPES if scores[scope] > 0]
    return tuple(sorted(hits, key=lambda scope: (-scores[scope], SCOPES.index(scope)))[:3])


def route_library(prompt, library, incumbent=None):
    scopes = route_scopes(prompt)
    modules = [] if not scopes else [m for m in library.modules if m.module_id in scopes]
    return scopes, modules


def render_solver_messages(prompt, condition, libraries):
    if condition == "guard_only":
        text = GUARD
        scopes = []
    elif condition == "incumbent":
        text = GUARD + "\n\n" + libraries["incumbent"].render()
        scopes = list(SCOPES)
    else:
        library = libraries[condition]
        scopes, modules = route_library(prompt, library, libraries.get("incumbent"))
        text = GUARD + "\n\n" + libraries["incumbent"].render()
        if modules:
            text += "\n\n" + "\n\n".join("[{}]\n{}".format(m.module_id, m.text)
                                            for m in modules)
    return [{"role": "system", "content": text}, {"role": "user", "content": prompt}], scopes


def word_count(text):
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", text))


def _tokenize_card(text):
    return re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", text)


def _contains_forbidden_ngram(text, forbidden_texts, length=5):
    tokens = [token.lower() for token in _tokenize_card(text)]
    if len(tokens) < length:
        return False
    for source in forbidden_texts:
        source_tokens = [token.lower() for token in _tokenize_card(source)]
        grams = {tuple(source_tokens[i:i + length]) for i in range(len(source_tokens) - length + 1)}
        if any(tuple(tokens[i:i + length]) in grams for i in range(len(tokens) - length + 1)):
            return True
    return False


def card_valid(library, edit, scope, forbidden_texts=()):
    if edit.module_id != scope or edit.operation != "replace":
        return False
    text = edit.new_text.strip()
    if word_count(text) > 20 or "\n" in text or not text:
        return False
    if sum(text.count(mark) for mark in ".!?。！？") > 1:
        return False
    if re.search(r"\d|https?://|www\.", text):
        return False
    if any(mark in text for mark in ('"', "'", "“", "”", "‘", "’")):
        return False
    # Interior title-case words can indicate a copied name.
    forbidden_names = {token for source in forbidden_texts for token in _tokenize_card(source)
                       if token[:1].isupper() and token.upper() != token}
    for index, token in enumerate(_tokenize_card(text)):
        initial_verbs = {"Follow", "Preserve", "Keep", "Match", "Include", "Use", "Respect",
                         "Satisfy", "Ensure", "Write", "Avoid", "Start", "End", "Count", "Check",
                         "Repeat", "Separate", "Return", "Place", "Apply", "Verify", "Maintain", "Limit"}
        if token in forbidden_names and not (index == 0 and token in initial_verbs):
            return False
        if index and token[:1].isupper() and token.upper() != token:
            return False
    if _contains_forbidden_ngram(text, forbidden_texts):
        return False
    return True


def scoped_initial_library():
    return SkillLibrary(tuple(SkillModule(scope, FALLBACKS[scope]) for scope in SCOPES))


INCUMBENT_PROCEDURE = ("Before answering, identify each explicit content, format, length, and ordering requirement. "
                       "Draft an answer that satisfies all requirements together. Check the draft against each "
                       "requirement, including exact strings, counts, and boundary conditions, then revise any "
                       "violation. Keep this checking process out of the final answer unless the user requests it.")


def incumbent_library():
    return SkillLibrary((SkillModule("procedure", INCUMBENT_PROCEDURE),))


def historical_examples():
    return json.loads((ROOT / "configs/editor_examples.json").read_bytes())


def editor_payload(library, scope, variant, family, examples):
    payload = {"base_library_sha256": library.sha256, "module_id": scope,
               "current_card": next(m.text for m in library.modules if m.module_id == scope),
               "strategy": ("Preserve already satisfied behavior; make the card concise and "
                            "protect correct output." if variant == "preserve_first" else
                            "Use concrete checks for the scoped constraint; keep the final answer direct."),
               "max_words": 20, "response_instruction": "Return exactly the five JSON string fields."}
    records = []
    for example in examples.get(scope, []):
        record = {"prompt": example["prompt"], "response": example["response"]}
        record["outcome"] = (example.get("outcome") if family == "historical_feedback" else "MASKED")
        records.append(record)
    payload["historical_examples"] = records
    return payload


def build_editor_messages(library, scope, variant, family, examples):
    payload = editor_payload(library, scope, variant, family, examples)
    return [{"role": "system", "content": runtime_config()["editor_system"]},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)}]


def make_request(request_id, messages, cap, metadata):
    return {"request_id": request_id, "messages": messages, "max_new_tokens": cap,
            "metadata": metadata, "seed": experiment_seed("generation")}


def parse_card_response(raw, library, scope, forbidden_texts=()):
    try:
        edit = parse_edit(raw, library, max_new_text_chars=512)
        if not card_valid(library, edit, scope, forbidden_texts):
            raise ValueError("card violates scope or 20-word cap")
        return apply_edit(library, edit, max_new_text_chars=512), None
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        fallback = SkillLibrary(tuple(SkillModule(m.module_id, FALLBACKS[m.module_id])
                                       if m.module_id == scope else m for m in library.modules),
                                version=library.version + 1, parent_sha256=library.sha256)
        return fallback, str(exc)


def score_one(evaluator, task, response):
    inp = evaluator.InputExample(key=task["key"], instruction_id_list=task["instruction_id_list"],
                                 prompt=task["prompt"], kwargs=task["kwargs"])
    mapping = {task["prompt"]: response}
    strict = evaluator.test_instruction_following_strict(inp, mapping)
    loose = evaluator.test_instruction_following_loose(inp, mapping)
    return {"strict_prompt_success": bool(strict.follow_all_instructions),
            "strict_instruction_success": list(strict.follow_instruction_list),
            "loose_prompt_success": bool(loose.follow_all_instructions),
            "loose_instruction_success": list(loose.follow_instruction_list)}


class FollowupRunner:
    def __init__(self, plan_dir, out_dir, backend, vendor=None, evaluator=None,
                 wall_time_cap_seconds=None, started_monotonic=None):
        self.plan_dir, self.out = Path(plan_dir).resolve(), Path(out_dir).resolve()
        self.backend = backend
        self.vendor = Path(vendor or ROOT / "vendor/ifeval").resolve()
        verify_vendor(self.vendor)
        self.out.mkdir(parents=True, exist_ok=True)
        if any(path.name != "backend" for path in self.out.iterdir()):
            raise ValueError("output directory must be empty")
        self.runtime = runtime_config()
        _, split_rows, _ = load_design(self.plan_dir)
        self.examples = historical_examples()
        self.forbidden_texts = [item for examples in self.examples.values() for item in
                                [e["prompt"] for e in examples] + [e["response"] for e in examples]]
        self.evaluator = evaluator if evaluator is not None else load_official_evaluator(self.vendor)
        self.call_index = 0
        self.events = []
        self.raw_rows = []
        self._request_ids = set()
        # The time budget includes model loading.
        self.started = (time.perf_counter() if started_monotonic is None
                        else started_monotonic)
        self.wall_time_cap_seconds = wall_time_cap_seconds
        (self.out / "execution_freeze.json").write_bytes(canonical({
            "runtime": self.runtime, "created_at_utc": now()}))
        save_split_snapshot(self.out, split_rows)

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
                raise RuntimeError("cache hits are forbidden during fresh follow-up collection")
            row["experiment_request"] = request
            self.raw_rows.append(row)
            append_jsonl(self.out / "responses.jsonl", row)
        return rows

    def generate_libraries(self):
        libraries = {}
        for family in FAMILIES:
            for variant in VARIANTS:
                library = scoped_initial_library()
                for scope in SCOPES:
                    self.call_index += 1
                    rid = "followup-editor-{:03d}-{}-{}-{}".format(
                        self.call_index, family, variant, scope)
                    messages = build_editor_messages(library, scope, variant, family, self.examples)
                    request = make_request(rid, messages, EDITOR_CAP,
                                           {"stage": "editor", "family": family,
                                            "variant": variant, "scope": scope})
                    row = self.infer([request])[0]
                    parsed, rejection = parse_card_response(row["response"], library, scope,
                                                            self.forbidden_texts)
                    self.event("editor_card", request_id=rid, family=family, variant=variant,
                               scope=scope,
                               rejection_reason=rejection,
                               historical_example_count=len(self.examples.get(scope, [])))
                    library = parsed
                libraries[family + "_" + variant] = library
        return libraries

    def solve_conditions(self, tasks, conditions, libraries, stage):
        requests = []
        for task in tasks:
            for condition in conditions:
                messages, scopes = render_solver_messages(task["prompt"], condition, libraries)
                self.call_index += 1
                rid = "followup-{}-{:05d}-{}-{}".format(stage, self.call_index, task["key"], condition)
                requests.append(make_request(rid, messages, SOLVER_CAP,
                                              {"stage": stage, "condition": condition,
                                               "task_key": task["key"], "routed_scopes": list(scopes),
                                               "role": stage}))
        results = []
        random.Random(self.runtime["request_order_seed"]).shuffle(requests)
        for start in range(0, len(requests), 4):
            results.extend(self.infer(requests[start:start + 4]))
        return results

    def score_rows(self, rows, task_index):
        scored = []
        for row in rows:
            metadata = row["experiment_request"]["metadata"]
            task = task_index[typed_key(metadata["task_key"])]
            score = score_one(self.evaluator, task, row["response"])
            scored.append({"request_id": row["request_id"], "task_key": task["key"],
                           "condition": metadata["condition"], "stage": metadata["stage"],
                           "routed_scopes": metadata.get("routed_scopes", []), **score})
        for row in scored:
            append_jsonl(self.out / "scored.jsonl", row)
        return scored

    def run_experiment1(self):
        _, _, roles = load_design(self.plan_dir)
        tasks = task_rows(self.plan_dir, "calibration")
        official = {typed_key(t["key"]): t for t in read_jsonl(ROOT / "vendor/ifeval/data/input_data.jsonl")}
        libraries = self.generate_libraries()
        libraries["incumbent"] = incumbent_library()
        libraries["guard_only"] = incumbent_library()
        conditions = ("incumbent", "guard_only", "label_masked_preserve_first",
                      "label_masked_operational", "historical_preserve_first",
                      "historical_operational")
        libraries["label_masked_preserve_first"] = libraries["label_masked_feedback_preserve_first"]
        libraries["label_masked_operational"] = libraries["label_masked_feedback_operational"]
        libraries["historical_preserve_first"] = libraries["historical_feedback_preserve_first"]
        libraries["historical_operational"] = libraries["historical_feedback_operational"]
        (self.out / "libraries_before_calibration.json").write_bytes(canonical({
            key: value.as_dict() for key, value in libraries.items()}))
        scored = self.score_rows(self.solve_conditions(tasks, conditions, libraries, "calibration"), official)
        counts = {condition: sum(r["strict_prompt_success"] for r in scored if r["condition"] == condition)
                  for condition in conditions}
        learned_order = ("historical_preserve_first", "historical_operational")
        learned = min(learned_order, key=lambda c: (-counts[c], learned_order.index(c)))
        blind = min(("label_masked_preserve_first", "label_masked_operational"),
                    key=lambda c: (-counts[c], ("label_masked_preserve_first",
                                                "label_masked_operational").index(c)))
        static_order = ("incumbent", "guard_only", blind)
        static = min(static_order, key=lambda c: (-counts[c], static_order.index(c)))
        def diffs(a, b):
            aa = {typed_key(r["task_key"]): r["strict_prompt_success"] for r in scored if r["condition"] == a}
            bb = {typed_key(r["task_key"]): r["strict_prompt_success"] for r in scored if r["condition"] == b}
            values = [int(aa[k]) - int(bb[k]) for k in aa]
            return {"gain": sum(values), "improved": sum(v > 0 for v in values),
                    "regressed": sum(v < 0 for v in values), "unchanged": sum(v == 0 for v in values)}
        gate = {"over_incumbent": diffs(learned, "incumbent"),
                "over_best_static": diffs(learned, static), "learned": learned, "blind": blind,
                "best_static": static}
        chosen_variant = learned[len("historical_"):]
        valid_scopes = {e["scope"] for e in self.events if e.get("event") == "editor_card"
                        and e["family"] == "historical_feedback" and e["variant"] == chosen_variant
                        and e["rejection_reason"] is None}
        routed_tasks = sum(1 for row in scored if row["condition"] == learned
                           and valid_scopes.intersection(row.get("routed_scopes", [])))
        gate["routed_tasks"] = routed_tasks
        gate["valid_historical_scopes"] = sorted(valid_scopes)
        gate["differs_from_static_renderings"] = all(any(
            render_solver_messages(t["prompt"], learned, libraries)[0] !=
            render_solver_messages(t["prompt"], baseline, libraries)[0]
            for t in tasks) for baseline in ("incumbent", "guard_only", blind))
        gate["go"] = (gate["over_incumbent"]["gain"] >= 2 and gate["over_best_static"]["gain"] >= 2
                       and gate["over_incumbent"]["regressed"] <= 3
                       and gate["routed_tasks"] >= 16
                       and gate["differs_from_static_renderings"])
        frozen = {"runtime_config": self.runtime,
                  "confirmation_task_keys": [row["task_key"] for row in roles["confirmation"]],
                  "libraries": {k: v.as_dict() for k, v in libraries.items()},
                  "selected": gate, "frozen_before_confirmation": now(),
                  "calibration_counts": counts, "go": gate["go"]}
        (self.out / "freeze.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
        self.event("calibration_frozen", **gate)
        self._write_manifest("experiment1_complete")
        return frozen

    def run_experiment2(self, freeze_path):
        freeze = json.loads(Path(freeze_path).read_bytes(), object_hook=mask_hash_fields)
        local_freeze = self.out / "freeze.json"
        if not freeze.get("frozen_before_confirmation") or not config_matches(freeze["runtime_config"], self.runtime):
            raise ValueError("confirmation requires the matching calibration settings")
        tasks = task_rows(self.plan_dir, "confirmation")
        if "confirmation_task_keys" in freeze:
            keys = {task["key"] for task in tasks}
            if set(freeze["confirmation_task_keys"]) != keys:
                raise ValueError("confirmation panel differs from calibration plan")
        if local_freeze.exists() and json.loads(local_freeze.read_bytes(), object_hook=mask_hash_fields) != freeze:
            raise ValueError("confirmation output contains a different calibration selection")
        local_freeze.write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.event("confirmation_started", tasks=len(tasks), conditions=4)
        official = {typed_key(t["key"]): t for t in read_jsonl(ROOT / "vendor/ifeval/data/input_data.jsonl")}
        libraries = {key: SkillLibrary(tuple(SkillModule(**m) for m in value["modules"]),
                                        version=value.get("version", 0),
                                        parent_sha256=value.get("parent_sha256"))
                     for key, value in freeze["libraries"].items()}
        selected_blind = freeze["selected"]["blind"]
        selected_learned = freeze["selected"]["learned"]
        runtime = {"incumbent": libraries["incumbent"], "guard_only": libraries["guard_only"],
                   "selected_label_masked_scoped": libraries[selected_blind],
                   "selected_historical_scoped": libraries[selected_learned]}
        conditions = tuple(runtime)
        scored = self.score_rows(self.solve_conditions(tasks, conditions, runtime, "confirmation"), official)
        summary = {"conditions": {c: sum(r["strict_prompt_success"] for r in scored if r["condition"] == c)
                                   for c in conditions}, "tasks": len(tasks),
                   "status": "complete"}
        (self.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
        self.event("confirmation_completed", tasks=len(tasks), responses=len(scored))
        self._write_manifest("experiment2_complete")
        return summary

    def _write_manifest(self, status):
        metadata = [row.get("experiment_request", {}).get("metadata", {}) for row in self.raw_rows]
        stage = "experiment1" if any(m.get("stage") == "calibration" for m in metadata) else "experiment2"
        manifest = {"schema": "scoped_skill_followup_run_v1", "status": status,
                    "stage": stage, "expected_requests": 420 if stage == "experiment1" else 896,
                    "raw_rows": len(self.raw_rows),
                    "elapsed_seconds": time.perf_counter() - self.started,
                    "wall_time_cap_seconds": self.wall_time_cap_seconds,
                    "created_at_utc": now()}
        (self.out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--vendor", type=Path, default=ROOT / "vendor/ifeval")
    parser.add_argument("--stage", choices=("experiment1", "experiment2"), required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--wall-time-cap", type=float,
                        help="Frozen wall-time allowance in seconds; required for experiment2.")
    args = parser.parse_args()
    if not args.model:
        raise SystemExit("--model is required for GPU runs; use unit tests with a fake backend for CPU checks")
    if args.stage == "experiment1":
        wall_cap = min(4500.0, args.wall_time_cap) if args.wall_time_cap is not None else 4500.0
    else:
        if args.wall_time_cap is None:
            raise SystemExit("--wall-time-cap is required for experiment2; pass the frozen remaining global allowance")
        if args.wall_time_cap <= 0 or args.wall_time_cap > 11700:
            raise SystemExit("experiment2 --wall-time-cap must be in (0, 11700]")
        wall_cap = args.wall_time_cap
    from real_rsi.transformers_backend import Backend
    backend_out = args.out / "backend"
    process_started = time.perf_counter()
    backend = Backend(args.model, backend_out, batch_size=4, attention="sdpa")
    try:
        runner = FollowupRunner(args.plan, args.out, backend, args.vendor,
                                wall_time_cap_seconds=wall_cap,
                                started_monotonic=process_started)
        if args.stage == "experiment1":
            runner.run_experiment1()
        else:
            if not args.freeze:
                raise SystemExit("--freeze is required for experiment2")
            runner.run_experiment2(args.freeze)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
