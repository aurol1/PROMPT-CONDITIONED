from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_model_comparisons as run
from evaluator_stub import use_test_seed


@use_test_seed
class ModelComparisonRequestsTest(unittest.TestCase):
    def test_control_text_and_empty_fallback(self):
        prompt = "  A short story.\n\nPlease sing!  Only vowels?\nA useful remark.  "
        full, n_full = run.messages_and_count("full", prompt)
        simple, n_simple = run.messages_and_count("simple", prompt)
        header = run.render_messages("compiled", "Please use JSON format.")[0]["content"]
        header, separator, _ = header.partition("\n- ")
        self.assertTrue(separator)
        self.assertEqual(full[0]["content"], header + separator + prompt)
        self.assertEqual(simple[0]["content"], header + separator + "Please sing!\n- Only vowels?")
        self.assertEqual((n_full, n_simple), (1, 2))
        self.assertEqual(simple[1], full[1])
        self.assertEqual(full[1], {"role": "user", "content": prompt})
        fallback, n = run.messages_and_count("simple", "A useful remark.")
        self.assertEqual((fallback[0]["content"], n), (run.BRIEF, 0))

    def test_frozen_core_pairs_and_compiler_messages(self):
        tasks = run.get_tasks("ifeval", None)
        prompts = {t["key"]: t["prompt"] for t in tasks}
        instruction_ids = {value for t in tasks for value in t["instruction_id_list"]}
        with tempfile.TemporaryDirectory() as tmp:
            all_ids = set()
            for stage in run.CORE:
                directory = Path(tmp) / stage
                requests = run.prepare(stage, tasks, directory)
                self.assertEqual(requests, run.prepare(stage, tasks, directory))
                self.assertEqual(requests, run.gpu.load_requests(directory / "requests.jsonl"))
                pairs = {(r["metadata"]["task_key"], r["metadata"]["condition"]) for r in requests}
                self.assertEqual(pairs, {(k, arm) for k in prompts for arm in run.STAGES[stage][2]})
                for r in requests:
                    k, arm = r["metadata"]["task_key"], r["metadata"]["condition"]
                    self.assertEqual(r["messages"][1], {"role": "user", "content": prompts[k]})
                    self.assertEqual([m["role"] for m in r["messages"]], ["system", "user"])
                    self.assertFalse(any(tag in r["messages"][0]["content"] for tag in instruction_ids))
                    if arm in ("compiled", "incumbent"):
                        self.assertEqual(r["messages"], run.render_messages(arm, prompts[k]))
                    self.assertNotIn(r["request_id"], all_ids)
                    all_ids.add(r["request_id"])
            self.assertEqual(len(all_ids), 408)

    def test_ablations_change_only_the_intended_inputs(self):
        tasks = run.get_tasks("ifeval", None)
        changed = dict.fromkeys(run.ABLATIONS, 0)
        for task in tasks:
            prompt = task["prompt"]
            compiled = run.render_messages("compiled", prompt)
            clauses = [c["text"] for c in run.extract_clauses(prompt)]
            for arm in changed:
                messages, count = run.messages_and_count(arm, prompt)
                changed[arm] += messages != compiled
                if not clauses:
                    self.assertEqual(messages, compiled)
                elif arm == "user-list":
                    listing = compiled[0]["content"][len(run.BRIEF) + 2:]
                    self.assertEqual(messages[0]["content"], run.BRIEF)
                    self.assertEqual(messages[1]["content"], listing + "\n\n" + prompt)
                else:
                    self.assertEqual(messages[1], compiled[1])
                    items = messages[0]["content"][len(run.LIST_HEADER) + 2:].split("\n- ")
                    if arm == "cap1":
                        self.assertEqual(items, clauses[:1])
                    else:
                        self.assertEqual([len(s.split()) for s in items], [len(s.split()) for s in clauses])
                        words = " ".join(items).split()
                        self.assertEqual(words, prompt.split()[:len(words)])
                    self.assertEqual(len(items), count)
        self.assertEqual(changed, {"cap1": 34, "user-list": 96, "prefix": 86})
        by_model = {model: [] for model in run.MODELS}
        for stage in run.GROUPS["matrix"]:
            model, _, arms = run.STAGES[stage]
            by_model[model].extend(arms)
        by_model["llama"].extend(("compiled", "brief", "incumbent"))
        for arms in by_model.values():
            self.assertCountEqual(arms, run.MATRIX_ARMS)

    def test_history_and_fixed_card_switch_metric(self):
        tasks = run.get_tasks("ifeval", None)
        run.history.verify_reserve(tasks)
        different = sum(run.history.messages("initial", t["prompt"])[0] !=
                        run.history.messages("historical", t["prompt"])[0] for t in tasks)
        self.assertEqual(different, 4)
        probes = run.history.probe_tasks()
        scores = []
        for t in probes:
            self.assertEqual(run.history.messages("incumbent", t["prompt"])[0],
                             run.render_messages("incumbent", t["prompt"]))
            for arm in run.history.PROBE_ARMS:
                count = t["target"] if arm == "historical" else 1
                result = run.history.count_answer(t, "text" + t["symbol"] * count)
                scores.append(dict(task_key=t["key"], condition=arm, observed_count=result["observed"],
                                   strict_prompt_success=result["strict_prompt_success"]))
        report = run.history.probe_report(probes, scores)
        self.assertEqual(report["pairs"], 24)
        self.assertEqual(report["conditions"]["incumbent"], {"both_pass": 0, "variants_pass": 24})
        self.assertEqual(report["comparisons"]["historical_minus_initial"]["ci95_pp"], [100, 100])
        with self.assertRaises(ValueError):
            run.history.probe_report(probes, scores[:-1])

    def test_unchanged_responses_are_reused_only_within_a_model(self):
        tasks = run.get_tasks("ifeval", None)
        baseline = [{"task_key": t["key"], "request_id": str(t["key"]), "condition": arm}
                    for t in tasks for arm in ("compiled", "incumbent")]
        state = {"identity": {"model": "A", "tokenizer": "T"}, "effective_generation": {}}
        with tempfile.TemporaryDirectory() as tmp:
            args = type("Args", (), {"out": Path(tmp)})()
            with patch.object(run, "score_generated", return_value=(baseline, state)), \
                 patch.object(run, "source_info", return_value={}):
                scores = []
                run.add_reference("qwen-cap1", tasks, args, None, scores, state, {})
                reused = {s["task_key"] for s in scores if "reused_compiled_request_id" in s}
                self.assertEqual(reused, {t["key"] for t in tasks if len(run.extract_clauses(t["prompt"])) <= 1})
                different = dict(state, identity={"model": "B", "tokenizer": "T"})
                with self.assertRaisesRegex(ValueError, "different checkpoints"):
                    run.add_reference("qwen-cap1", tasks, args, None, [], different, {})

    def test_ifbench_scorer_is_selected_by_benchmark_for_every_model(self):
        for stage in run.GROUPS["transfer"] + run.GROUPS["transfer-incumbent"]:
            model, _, arms = run.STAGES[stage]
            self.assertEqual(run.reference_for(stage), run.IFBENCH_BASE[model] if arms == ("incumbent",) else None)
            record = {"request_id": "r", "request": {"metadata": {"task_key": 7, "condition": "compiled",
                       "body_items": 1}}, "prompt_tokens": 21, "response": "sample"}
            passing = {"strict_prompt_success": True, "strict_instruction_success": [True]}
            with patch.object(run, "completed", return_value=([record], {})), \
                 patch.object(run, "run_ifbench_scorer", return_value={"r": passing}) as checker:
                rows, _ = run.score_generated(stage, [{"key": 7, "instruction_id_list": ["example"]}],
                                              [], None, None, None)
                checker.assert_called_once()
                self.assertTrue(rows[0]["strict_prompt_success"])

    def test_seventh_clause_and_conflicting_orders(self):
        audit = run.composition.compiler_audit(run.get_tasks("ifeval", None))
        self.assertEqual(audit["official_instructions_per_task"], {1: 46, 2: 42, 3: 14})
        forward, backward = audit["conflicting_order_examples"]
        self.assertEqual(forward["copied"], list(reversed(backward["copied"])))
        self.assertEqual(len(audit["seventh_requirement_counts"]), 7)
        self.assertEqual(set(audit["seventh_requirement_counts"].values()), {2})
        panel = run.get_tasks("load7", None)
        for t in panel:
            standard, six = run.messages_and_count("compiled", t["prompt"])
            extra, seven = run.messages_and_count("cap7", t["prompt"])
            self.assertEqual((six, seven), (6, 7))
            self.assertEqual(extra[1], standard[1])
            seventh_text = t["prompt"].splitlines()[-1]
            self.assertEqual(extra[0]["content"], standard[0]["content"] + "\n- " + seventh_text)
        run.composition.verify_compatibility(panel, run.load_official_evaluator(run.VENDOR))


if __name__ == "__main__":
    unittest.main()
