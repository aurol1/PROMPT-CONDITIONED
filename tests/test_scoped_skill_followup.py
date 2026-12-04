import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import run_scoped_skill_followup as followup
from real_rsi import SkillLibrary, SkillModule, SkillEdit
from evaluator_stub import evaluator, use_test_seed


@use_test_seed
class ScopedFollowupTests(unittest.TestCase):
    class FakeBackend:
        def generate(self, requests):
            rows = []
            for request in requests:
                metadata = request["metadata"]
                if metadata.get("stage") == "editor":
                    payload = json.loads(request["messages"][1]["content"])
                    response = json.dumps({
                        "base_library_sha256": payload["base_library_sha256"],
                        "module_id": payload["module_id"], "operation": "replace",
                        "new_text": "Follow this scoped requirement exactly",
                        "rationale": "Concise reusable rule"})
                else:
                    response = "A short answer."
                rows.append({"status": "complete", "request_id": request["request_id"],
                             "response": response, "cache_hit": False,
                             "prompt_tokens": 10, "output_tokens": 1,
                             "finish_reason": "eos", "truncated": False})
            return rows

    def test_no_hit_routes_to_incumbent_modules(self):
        library = followup.scoped_initial_library()
        self.assertEqual(followup.route_scopes("Explain relativity."), ())
        incumbent = followup.incumbent_library()
        messages, scopes = followup.render_solver_messages("Explain relativity.",
                                                           "label_masked_preserve_first",
                                                           {"label_masked_preserve_first": library,
                                                            "incumbent": incumbent})
        self.assertEqual(scopes, ())
        self.assertEqual(messages[0]["content"], followup.GUARD + "\n\n" + incumbent.render())

    def test_hit_appends_scoped_cards_to_incumbent(self):
        scoped = followup.scoped_initial_library()
        incumbent = followup.incumbent_library()
        messages, scopes = followup.render_solver_messages(
            "Write exactly three words in English.",
            "historical_preserve_first",
            {"historical_preserve_first": scoped, "incumbent": incumbent})
        self.assertIn("length_constraints", scopes)
        self.assertIn(incumbent.render(), messages[0]["content"])
        self.assertIn(scoped.modules[6].text, messages[0]["content"])

    def test_editor_context_only_masks_outcomes(self):
        library = followup.scoped_initial_library()
        examples = {"keywords": [{"prompt": "include a phrase", "response": "a phrase",
                                   "outcome": True}]}
        masked = followup.editor_payload(library, "keywords", "preserve_first",
                                         "label_masked_feedback", examples)
        historical = followup.editor_payload(library, "keywords", "preserve_first",
                                             "historical_feedback", examples)
        self.assertEqual([{k: x[k] for k in ("prompt", "response")} for x in masked["historical_examples"]],
                         [{k: x[k] for k in ("prompt", "response")} for x in historical["historical_examples"]])
        self.assertEqual(masked["historical_examples"][0]["outcome"], "MASKED")
        self.assertTrue(historical["historical_examples"][0]["outcome"])

    def test_card_leakage_checks(self):
        library = followup.scoped_initial_library()
        valid = SkillEdit(library.sha256, "keywords", "replace",
                          "Include required words exactly and preserve meaning", "short")
        self.assertTrue(followup.card_valid(library, valid, "keywords"))
        for text in ("Include exactly 3 words", "Use \"quoted\" text", "Visit https://example.com",
                     "Preserve Named Entity", "include a phrase from the source prompt here now"):
            edit = SkillEdit(library.sha256, "keywords", "replace", text, "short")
            self.assertFalse(followup.card_valid(library, edit, "keywords",
                                                  ["include a phrase from the source prompt here now"]))

    def test_runtime_config_is_self_consistent(self):
        config = followup.runtime_config()
        self.assertEqual(config["active_cards_max"], 3)
        self.assertEqual(config["initial_library"], followup.scoped_initial_library().as_dict())
        self.assertEqual(set(config["scope_order"]), set(followup.SCOPES))

    def test_cluster_sign_flip_is_two_sided_and_cluster_aware(self):
        import analyze_scoped_skill_followup as analyzer
        # Two of the four possible cluster assignments are equally extreme.
        rows = [{"cluster": "a", "left": True, "right": False},
                {"cluster": "b", "left": True, "right": False}]
        result = analyzer.cluster_sign_flip(rows, "left", "right", repetitions=20, seed=4)
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["tasks"], 2)
        self.assertEqual(result["sign_flip_mode"], "exact")
        self.assertEqual(result["sign_flip_repetitions"], 4)
        self.assertEqual(result["two_sided_p_value"], 0.5)

    def test_cluster_sign_flip_rejects_empty_or_invalid_repetitions(self):
        import analyze_scoped_skill_followup as analyzer
        with self.assertRaises(ValueError):
            analyzer.cluster_sign_flip([], "left", "right")
        with self.assertRaises(ValueError):
            analyzer.cluster_sign_flip([{"cluster": "a", "left": True, "right": False}],
                                       "left", "right", repetitions=0)

    def test_experiment1_cpu_simulation_freezes_all_editor_families(self):
        plan = ROOT / "configs/ifeval_split"
        with tempfile.TemporaryDirectory() as directory:
            runner = followup.FollowupRunner(plan, directory, self.FakeBackend(), evaluator=evaluator())
            frozen = runner.run_experiment1()
            self.assertEqual(set(frozen["calibration_counts"]),
                             {"incumbent", "guard_only", "label_masked_preserve_first",
                              "label_masked_operational", "historical_preserve_first",
                              "historical_operational"})
            self.assertEqual(len(runner.raw_rows), 420)
            self.assertTrue((Path(directory) / "freeze.json").exists())
            import analyze_scoped_skill_followup as analyzer
            report = analyzer.analyze(directory, "experiment1")
            self.assertEqual(report["status"], "checks_passed")

    def test_experiment2_writes_events_and_copies_freeze(self):
        plan = ROOT / "configs/ifeval_split"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner1 = followup.FollowupRunner(plan, root / "exp1", self.FakeBackend(), evaluator=evaluator())
            runner1.run_experiment1()
            runner2 = followup.FollowupRunner(plan, root / "exp2", self.FakeBackend(), evaluator=evaluator())
            summary = runner2.run_experiment2(root / "exp1" / "freeze.json")
            self.assertEqual(summary["tasks"], 224)
            self.assertTrue((root / "exp2" / "events.jsonl").exists())
            self.assertTrue((root / "exp2" / "freeze.json").exists())
            import analyze_scoped_skill_followup as analyzer
            report = analyzer.analyze(root / "exp2", "experiment2")
            self.assertEqual(report["status"], "checks_passed")


if __name__ == "__main__":
    unittest.main()
