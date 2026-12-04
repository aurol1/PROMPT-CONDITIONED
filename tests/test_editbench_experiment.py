import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from editbench.experiment import Config, OutcomeBank, POLICIES, candidate_pool, optimize, run_world
from editbench.tasks import build_suite


class ProtocolTests(unittest.TestCase):
    def test_optimizer_never_requests_test_data(self):
        suite = build_suite(11, 16)
        bank = OutcomeBank(suite)
        cfg = Config(rounds=2, n_per_family=16, probe_per_family=8, gate_per_family=8)
        for p in POLICIES:
            optimize(suite, bank, [0.1] * 10, p, 11, cfg)
        self.assertEqual(set(bank.cache), {'train', 'gate'})

    def test_exact_budget_and_frozen_no_evo(self):
        cfg = Config(rounds=2, n_per_family=16, probe_per_family=8, gate_per_family=8, candidate_cap=3)
        rows, events, _, _ = run_world(12, cfg)
        finals = [r for r in rows if r['round'] == 2]
        active = [r for r in finals if r['policy'] != 'NO_EVO']
        self.assertEqual({r['attempts'] for r in active}, {2})
        self.assertEqual({r['outcome_queries'] for r in active}, {672})
        baseline = [r for r in rows if r['policy'] == 'NO_EVO']
        self.assertEqual(len({r['id_success'] for r in baseline}), 1)
        self.assertTrue(all(r['attempts'] == 0 for r in baseline))

    def test_pool_identity_and_seed_replay(self):
        s = build_suite(13, 16)
        pool = candidate_pool(s, 13, 3)
        self.assertTrue(all(len(p) == 3 and s.initial[i] in p for i, p in enumerate(pool)))
        cfg = Config(rounds=2, n_per_family=16, probe_per_family=8, gate_per_family=8, candidate_cap=3)
        self.assertEqual(run_world(13, cfg), run_world(13, cfg))

    def test_gate_cannot_be_reused_silently(self):
        with self.assertRaises(ValueError):
            run_world(14, Config(rounds=3, n_per_family=16))


if __name__ == '__main__':
    unittest.main()
