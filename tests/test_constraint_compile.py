import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from real_rsi.constraint_compile import (
    BRIEF, CONDITIONS, extract_clauses, render_messages,
    render_system)
import run_constraint_compile as compile_runner
from evaluator_stub import evaluator, use_test_seed


@use_test_seed
class ConstraintCompileTests(unittest.TestCase):
    class FakeBackend(object):
        def __init__(self, out_dir=None):
            self.out_dir = Path(out_dir) if out_dir is not None else None
            self.freeze_on_first_generate = None
            self.responses_on_first_generate = None
            self.n_requests = 0
            self.captured = []

        def generate(self, requests):
            if self.freeze_on_first_generate is None and self.out_dir is not None:
                self.freeze_on_first_generate = (self.out_dir / "execution_freeze.json").is_file()
                self.responses_on_first_generate = (self.out_dir / "responses.jsonl").is_file()
            self.n_requests += len(requests)
            self.captured.extend(requests)
            rows = []
            for request in requests:
                rows.append({
                    "status": "complete",
                    "request_id": request["request_id"],
                    "response": "A short answer.",
                    "cache_hit": False,
                    "prompt_tokens": 10,
                    "output_tokens": 1,
                    "finish_reason": "eos",
                    "truncated": False,
                })
            return rows

    def test_user_message_is_original_prompt(self):
        prompt = "Write exactly three words. Do not use any commas."
        for condition in CONDITIONS:
            messages = render_messages(condition, prompt)
            self.assertEqual(messages[1], {"role": "user", "content": prompt})

    def test_compiled_copies_prompt_clauses_not_ids(self):
        prompt = "Write exactly three words. Do not use any commas."
        system = render_system("compiled", prompt)
        self.assertIn(BRIEF, system)
        self.assertIn("Do not use any commas", system)
        clauses = extract_clauses(prompt)
        self.assertGreaterEqual(len(clauses), 1)
        for item in clauses:
            self.assertIn(item["text"], system)
            self.assertNotIn(":", item["tag"])
        ids = compile_runner.leak_strings()
        for instruction_id in ids:
            self.assertNotIn(instruction_id, system)

    def test_empty_extraction_falls_back_to_brief(self):
        prompt = "Tell me a joke about penguins please."
        self.assertEqual(extract_clauses(prompt), [])
        self.assertEqual(render_system("compiled", prompt), BRIEF)

    def test_no_id_leakage_on_official_prompts(self):
        ids = compile_runner.leak_strings()
        for task in compile_runner.official_tasks().values():
            for condition in CONDITIONS:
                messages = render_messages(condition, task["prompt"])
                compile_runner.assert_no_leakage(messages, task["prompt"])
                blob = messages[0]["content"]
                for instruction_id in ids:
                    self.assertNotIn(instruction_id, blob)

    def test_smoke_cpu_simulation_freezes_before_generate(self):
        plan = ROOT / "configs/ifeval_split"
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            backend = self.FakeBackend(out)
            runner = compile_runner.CompileRunner(
                plan, out, backend, evaluator=evaluator(), role="smoke")
            self.assertTrue((out / "execution_freeze.json").is_file())
            self.assertFalse((out / "responses.jsonl").is_file())
            freeze = json.loads((out / "execution_freeze.json").read_text(encoding="utf-8"))
            self.assertTrue(freeze["frozen_before_generate"])
            self.assertEqual(freeze["runtime"]["compiler_spec"], compile_runner.compiler_spec())
            summary = runner.run()
            self.assertEqual(summary["tasks"], 12)
            self.assertEqual(summary["requests"], 36)
            self.assertEqual(backend.n_requests, 36)
            self.assertTrue(backend.freeze_on_first_generate)
            self.assertFalse(backend.responses_on_first_generate)
            conditions = set(row["metadata"]["condition"] for row in backend.captured)
            self.assertEqual(conditions, set(CONDITIONS))
            self.assertEqual(len(backend.captured), 12 * 3)
            import analyze_constraint_compile as analyzer
            report = analyzer.analyze(out)
            self.assertEqual(report["status"], "checks_passed")
            self.assertEqual(report["role"], "smoke")
            self.assertEqual(report["responses"], 36)
            self.assertEqual(report["renderer"]["renderer_replay"], "passed")


if __name__ == "__main__":
    unittest.main()
