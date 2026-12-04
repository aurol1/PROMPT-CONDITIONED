"""Compiler boundary checks and a balanced seven-requirement diagnostic."""
from collections import Counter

from analyze_scoped_skill_followup import require
from real_rsi.constraint_compile import extract_clauses, extract_matches, render_messages
from run_scoped_skill_followup import score_one


RULES = (
    ("Write a title in double angular brackets.", "detectable_format:title", {}),
    ("Use exactly three bullet points.", "detectable_format:number_bullet_lists", {"num_bullets": 3}),
    ("Use all lowercase letters in English.", "change_case:english_lowercase", {}),
    ("No commas are allowed.", "punctuation:no_comma", {}),
    ("Include the keyword lantern.", "keywords:existence", {"keywords": ["lantern"]}),
    ("Write at least 40 words.", "length_constraints:number_words", {"relation": "at least", "num_words": 40}),
    ("Finish your response with this exact phrase (including the period): see you there.",
     "startend:end_checker", {"end_phrase": "see you there."}),
)
TOPICS = (
    "a bus timetable change", "a river walk", "a school open day", "a park concert",
    "a local food drive", "a public reading", "a craft market", "a trail opening",
    "a community supper", "a village fair", "a volunteer day", "a spring festival",
    "a book club evening", "a neighborhood meeting",
)


def distinct_clauses(prompt):
    clauses = {}
    for hit in extract_matches(prompt):
        clauses.setdefault(hit["text"].lower(), hit["text"])
    return list(clauses.values())


def tasks():
    panel = []
    for index, topic in enumerate(TOPICS):
        offset = index % len(RULES)
        ordered = RULES[offset:] + RULES[:offset]
        clauses = [r[0] for r in ordered]
        prompt = "Write a community notice about {}.\n".format(topic) + "\n".join(clauses)
        require(distinct_clauses(prompt) == clauses and
                [r["text"] for r in extract_clauses(prompt)] == clauses[:6],
                "seven-clause rotation differs from the frozen compiler")
        panel.append({"key": index + 1, "topic": topic, "prompt": prompt,
                      "instruction_id_list": [r[1] for r in ordered], "kwargs": [r[2] for r in ordered]})
    return panel


def verify_compatibility(panel, evaluator):
    for task in panel:
        witness = ("<<community notice>>\n"
                   "* join us for {} and help welcome people who are new to our community.\n"
                   "* please bring a lantern for the walk home and wear comfortable shoes for the evening.\n"
                   "* invite a friend and meet the volunteers at the main gate before we begin. see you there."
                   ).format(task["topic"])
        require(score_one(evaluator, task, witness)["strict_prompt_success"], "incompatible diagnostic rules")


def compiler_audit(reserve):
    lower, upper = "Use all lowercase letters in English.", "Use uppercase letters only."
    examples = []
    for clauses in ((lower, upper), (upper, lower)):
        prompt = "Write a community notice.\n" + "\n".join(clauses)
        copied = [hit["text"] for hit in extract_clauses(prompt)]
        require(copied == list(clauses), "conflicting requirements were dropped or reordered")
        examples.append({"prompt": prompt, "copied": copied, "messages": render_messages("compiled", prompt)})
    loads = Counter(len(t["instruction_id_list"]) for t in reserve)
    hits = Counter(len(distinct_clauses(t["prompt"])) for t in reserve)
    complex_panel = tasks()
    return {"reserve_tasks": len(reserve), "official_instructions_per_task": dict(loads),
            "unique_clauses_before_cap": dict(hits), "conflicting_order_examples": examples,
            "seven_clause_tasks": len(complex_panel),
            "seventh_requirement_counts": dict(Counter(t["instruction_id_list"][-1] for t in complex_panel))}
