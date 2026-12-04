"""Frozen historical skills and the paired, fixed-card punctuation diagnostic."""
import json
import os
import random
from functools import lru_cache
from pathlib import Path

from analyze_scoped_skill_followup import quantile, require
from experiment_settings import experiment_seed
from real_rsi import SkillLibrary, SkillModule
from run_scoped_skill_followup import render_solver_messages, scoped_initial_library, score_one


ROOT = Path(__file__).resolve().parents[1]
HISTORY = Path(os.environ.get("PCC_HISTORY_RUN", ROOT / "runs/scoped-confirmation")).expanduser()
PROBE_ARMS = ("historical", "initial", "incumbent")
SYMBOLS = (("comma", ","), ("semicolon", ";"), ("colon", ":"), ("exclamation mark", "!"))
TOPICS = (
    "a library book swap", "a neighborhood picnic", "a pottery workshop", "a garden tour",
    "a museum opening", "a choir rehearsal", "a weekend walking group", "a local art fair",
    "an astronomy evening", "a chess club meeting", "a community bake sale", "a dance recital",
    "a photography exhibit", "a school concert", "a seed exchange", "a cycling festival",
    "a storytelling evening", "a knitting circle", "an outdoor film screening", "a fun run",
    "a neighborhood cleanup", "a farmers market", "a poetry reading", "a birdwatching walk",
)


@lru_cache(maxsize=1)
def frozen_libraries():
    frozen = json.loads((ROOT / "configs/frozen_cards.json").read_bytes())
    libraries = {arm: SkillLibrary(tuple(SkillModule(**module) for module in modules))
                 for arm, modules in frozen.items()}
    libraries["initial"] = scoped_initial_library()
    return libraries


def messages(arm, prompt):
    result, scopes = render_solver_messages(prompt, arm, frozen_libraries())
    return result, len(scopes) if arm != "incumbent" else None


def verify_reserve(tasks):
    split = ROOT / "configs/ifeval_split/split_manifest.jsonl"
    rows = [json.loads(line) for line in split.read_bytes().splitlines()]
    reserve = [row for row in rows if row["role"] == "reserve"]
    require({row["task_key"] for row in reserve} == {task["key"] for task in tasks}
            and not ({r["component_id"] for r in reserve} &
                     {r["component_id"] for r in rows if r["role"] != "reserve"}),
            "history comparison must use the disjoint 102-question reserve")


def archived_case_report(tasks, evaluator):
    directions = {"change_case:english_lowercase": "lower", "change_case:english_capital": "upper"}
    arms = {"selected_historical_scoped": "historical", "incumbent": "incumbent"}
    split = HISTORY / "plan_snapshot/split_manifest.jsonl"
    with split.open(encoding="utf-8") as source:
        confirmation = {r["task_key"] for r in map(json.loads, source) if r["role"] == "confirmation"}
    by_key = {task["key"]: task for task in tasks}
    grouped, case_index = {}, {}
    for key in sorted(confirmation):
        task = by_key[key]
        hits = [(i, directions[label]) for i, label in enumerate(task["instruction_id_list"])
                if label in directions]
        if not hits:
            continue
        system, active = messages("historical", task["prompt"])
        if not active:
            continue
        require(len(hits) == 1, "ambiguous case direction on " + str(key))
        index, direction = hits[0]
        case_index[key] = index
        grouped.setdefault(system[0]["content"], []).append({"task_key": key, "direction": direction})

    # Select groups using only prompts and the actual frozen renderer, before reading any score.
    groups = [{"system_message": system, "tasks": rows} for system, rows in grouped.items()
              if {r["direction"] for r in rows} == {"lower", "upper"}]
    selected = {r["task_key"]: r for group in groups for r in group["tasks"]}
    with (HISTORY / "scored.jsonl").open(encoding="utf-8") as source:
        saved = {r["request_id"]: r for r in map(json.loads, source) if r["stage"] == "confirmation"
                 and r["task_key"] in selected and r["condition"] in arms}
    with (HISTORY / "responses.jsonl").open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            req = row["experiment_request"]
            meta = req["metadata"]
            key, arm = meta["task_key"], arms.get(meta["condition"])
            if meta["stage"] != "confirmation" or key not in selected or arm is None:
                continue
            task = by_key[key]
            require(arm not in selected[key] and req["messages"] == messages(arm, task["prompt"])[0],
                    "duplicate response or different archived system on " + str(key))
            current = score_one(evaluator, task, row["response"])
            flags = current["strict_instruction_success"]
            original = saved.pop(row["request_id"])
            require(flags == original["strict_instruction_success"] and
                    current["strict_prompt_success"] == original["strict_prompt_success"],
                    "historical score mismatch")
            selected[key][arm] = {"case_pass": flags[case_index[key]],
                                  "whole_prompt_pass": current["strict_prompt_success"]}
    require(not saved and all(set(arms.values()) <= set(r) for r in selected.values()),
            "incomplete historical comparison")
    counts = {}
    for arm in arms.values():
        both = sum({r["direction"] for r in group["tasks"] if r[arm]["case_pass"]} == {"lower", "upper"}
                   for group in groups)
        counts[arm] = {"case_pass": sum(r[arm]["case_pass"] for r in selected.values()),
                       "groups_with_both_directions_passing": both}
    return {"confirmation_tasks": len(confirmation), "eligible_with_card": len(case_index),
            "groups_with_both_requirements": len(groups), "selected_tasks": len(selected),
            "conditions": counts, "groups": groups}


def probe_tasks():
    tasks = []
    for index, topic in enumerate(TOPICS):
        name, symbol = SYMBOLS[index % len(SYMBOLS)]
        pair = "p{:02d}".format(index + 1)
        variants = []
        for count, quantity, suffix in ((1, "one", ""), (2, "two", "s")):
            prompt = ("Write a short community notice about {}. Apply this punctuation rule "
                      "to the entire answer. Use exactly {} {}{} ({}).").format(
                          topic, quantity, name, suffix, symbol)
            variants.append({"key": pair + "-" + str(count), "pair": pair, "topic": topic,
                             "family": name, "symbol": symbol, "target": count, "prompt": prompt})
        for arm in PROBE_ARMS:
            left, right = (messages(arm, task["prompt"])[0][0] for task in variants)
            require(left == right, "the two variants must have identical system messages")
        require(messages("historical", variants[0]["prompt"])[0][0] !=
                messages("initial", variants[0]["prompt"])[0][0],
                "the diagnostic must activate the historically edited card")
        tasks.extend(variants)
    return tasks


def count_answer(task, answer):
    observed = answer.count(task["symbol"])
    passed = observed == task["target"]
    return {"observed": observed, "strict_prompt_success": passed, "strict_instruction_success": [passed]}


def paired_switch(rows, left, right):
    # Resample whole topic pairs within each of the four fixed symbol families.
    groups = [[int(row[left]) - int(row[right]) for row in rows if row["family"] == family]
              for family, _ in SYMBOLS]
    require(all(groups), "missing punctuation family")
    seed, repetitions = experiment_seed("card_switch_bootstrap"), 10000
    rng = random.Random(seed)
    n = len(rows)
    draws = [100 * sum(rng.choice(group) for group in groups for _ in group) / n
             for _ in range(repetitions)]
    return {"pairs": n, "left_pass": sum(row[left] for row in rows),
            "right_pass": sum(row[right] for row in rows),
            "improved": sum(row[left] and not row[right] for row in rows),
            "regressed": sum(row[right] and not row[left] for row in rows),
            "difference_pp": 100 * sum(map(sum, groups)) / n,
            "ci95_pp": [quantile(draws, .025), quantile(draws, .975)],
            "bootstrap_seed": seed, "bootstrap_repetitions": repetitions}


def probe_report(tasks, scores):
    by_key = {(row["condition"], row["task_key"]): row for row in scores}
    expected = {(arm, task["key"]) for arm in PROBE_ARMS for task in tasks}
    require(set(by_key) == expected and len(by_key) == len(scores), "incomplete or duplicate probe pairs")
    pairs = {}
    for task in tasks:
        pair = pairs.setdefault(task["pair"], {"pair": task["pair"], "topic": task["topic"],
                                               "family": task["family"]})
        for arm in PROBE_ARMS:
            counts = pair.setdefault(arm + "_counts", {})
            counts[str(task["target"])] = by_key[arm, task["key"]]["observed_count"]
    outcomes = list(pairs.values())
    for pair in outcomes:
        for arm in PROBE_ARMS:
            pair[arm] = pair[arm + "_counts"] == {"1": 1, "2": 2}
    return {"metric": "both variants pass their own mutually exclusive exact ASCII count",
            "pairs": len(outcomes), "family_pairs": {f: sum(x["family"] == f for x in outcomes) for f, _ in SYMBOLS},
            "conditions": {arm: {"both_pass": sum(p[arm] for p in outcomes),
                                 "variants_pass": sum(row["strict_prompt_success"] for row in scores
                                                      if row["condition"] == arm)} for arm in PROBE_ARMS},
            "comparisons": {"historical_minus_" + ref: paired_switch(outcomes, "historical", ref)
                            for ref in ("incumbent", "initial")},
            "pair_outcomes": outcomes}
