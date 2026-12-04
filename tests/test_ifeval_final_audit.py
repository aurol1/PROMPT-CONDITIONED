import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_ifeval_final_audit import choose_policies, CATEGORIES, STRATEGIES
from run_ifeval_final_audit import validate_plan
from prepare_ifeval_final_audit import prepare
from analyze_ifeval_final_audit import summarize
from evaluator_stub import TEST_SEED, use_test_seed


@use_test_seed
class FinalAuditTests(unittest.TestCase):
    def setUp(self):
        self.gains = {g: {s: 0.0 for s in STRATEGIES} for g in CATEGORIES}

    def test_ties_and_positive_gate_are_distinct(self):
        policy = choose_policies(self.gains)
        self.assertEqual(set(policy["source_by_group"].values()), {"decompose_check"})
        self.assertEqual(set(policy["source_positive_gate"].values()), {"incumbent"})

    def test_global_operator_uses_all_groups(self):
        self.gains["combination"]["decompose_check"] = .125
        self.gains["language"]["decompose_check"] = -.125
        self.gains["combination"]["observed_failure"] = .125
        policy = choose_policies(self.gains)
        self.assertEqual(policy["source_by_group"]["combination"], "decompose_check")
        self.assertEqual(set(policy["global_source_strategy"].values()), {"observed_failure"})

    def test_missing_source_label_rejected(self):
        del self.gains["language"]["minimal_patch"]
        with self.assertRaises(ValueError):
            choose_policies(self.gains)

    def test_full_real_plan_has_only_new_tasks(self):
        protocol, tasks, requests = validate_plan(ROOT / "configs/frozen_policy", ROOT / "vendor/ifeval")
        self.assertEqual(len(tasks), 71)
        self.assertEqual(len(requests), 426)
        self.assertEqual(len({r["request_id"] for r in requests}), 426)
        self.assertEqual(protocol["task_counts"], {"change_case": 20, "combination": 14, "length_constraints": 32, "language": 5})

    def mutate(self, filename, transform):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "plan"
        prepare(path)
        target = path / filename
        transform(target)
        return path

    def test_request_omission_rejected(self):
        def transform(path):
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        path = self.mutate("requests.jsonl", transform)
        with self.assertRaisesRegex(ValueError, "request matrix"):
            validate_plan(path, ROOT / "vendor/ifeval")

    def test_source_selection_switch_rejected(self):
        def transform(path):
            value = json.loads(path.read_text(encoding="utf-8"))
            value["policies"]["source_by_group"]["change_case"] = "minimal_patch"
            path.write_text(json.dumps(value), encoding="utf-8")
        path = self.mutate("protocol.json", transform)
        with self.assertRaisesRegex(ValueError, "Selection"):
            validate_plan(path, ROOT / "vendor/ifeval")

    def fixture(self):
        from prepare_ifeval_final_audit import CONDITIONS
        protocol = {"task_counts": {g: 2 for g in CATEGORIES}, "policies": choose_policies(self.gains),
                    "source_gains": self.gains, "bootstrap_seed": TEST_SEED, "bootstrap_repetitions": 100}
        records = []
        for group in CATEGORIES:
            for key in (1, 2):
                for condition in CONDITIONS:
                    records.append({"group_id": group, "task_key": key, "condition": condition,
                        "truncated": False, "strict": {"prompt_success": False, "instruction_success": [False]},
                        "loose": {"prompt_success": False, "instruction_success": [False]}})
        return protocol, records

    def test_analysis_is_paired_and_category_weighted(self):
        self.gains["change_case"]["decompose_check"] = .5
        self.gains["language"]["observed_failure"] = .75
        protocol, records = self.fixture()
        for row in records:
            if row["group_id"] == "change_case" and row["condition"] == "decompose_check":
                row["strict"] = {"prompt_success": True, "instruction_success": [True]}
        result = summarize(records, protocol)
        self.assertEqual(result["primary"]["category_macro_difference"], .25)
        self.assertEqual(result["primary"]["improved_tasks"], 2)
        self.assertEqual(result["primary"]["regressed_tasks"], 0)
        self.assertEqual(result["policies"]["uniform_edit_expectation"]["strict"]["macro_prompt_accuracy"], .0625)
        self.assertEqual(result["secondary_baseline_contrasts"]["source_by_group"]["incumbent"]["improved"], 2)
        self.assertEqual(result["secondary_baseline_contrasts"]["source_by_group"]["incumbent"]["category_macro_gain"], .25)
        self.assertEqual(result["posthoc_category_oracle"]["successes"], 2)
        self.assertEqual(result["posthoc_category_oracle"]["category_choices"]["change_case"], "decompose_check")

    def test_analysis_rejects_missing_and_duplicate_cells(self):
        protocol, records = self.fixture()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(records[:-1], protocol)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(records + [records[0]], protocol)


if __name__ == "__main__":
    unittest.main()
