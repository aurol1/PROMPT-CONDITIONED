import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from editbench.tasks import REFERENCES, SKILLS, SPLITS, _CANDIDATES, _FALLBACKS, build_suite, payload_id


class ReferenceTests(unittest.TestCase):
    def test_manual_edge_cases(self):
        examples = (
            (0, "\u2003Straße\t A-B  ", "strasse a-b"),
            (0, "", ""),
            (1, '"a,b","say ""hi""",, x ', ("a,b", 'say "hi"', "", " x ")),
            (2, (-4, -4, 0, 3, 6), -2),
            (3, (("b", 2), ("z", -1), ("a", 2)), (("z", -1), ("b", 2), ("a", 2))),
            (4, "29/02/2000", "2000-02-29"),
            (4, "29/02/1900", None),
            (4, "20240102", "2024-01-02"),
            (4, "2024-1-02", None),
            (4, " 2024-01-02 ", None),
            (5, ("https://x.invalid/?a+b=x%2By&a+b=&a+b=z+w#ignored", "a b"), ("x+y", "", "z w")),
            (5, ("https://x.invalid/?q=1", "absent"), ()),
            (6, ((5, 1), (2, 3), (5, 7), (10, 10)), ((1, 7), (10, 10))),
            (6, (), ()),
            (7, ("Straße", "STRASSE", "ﬃ", "FFI", "a", "A"), ("Straße", "ﬃ", "a")),
            (8, "//host/a/../b//", "//host/b"),
            (8, "../../a/../b", "../../b"),
            (8, "/../../a", "/a"),
            (8, "", "."),
            (9, (-4, 2, 7, 7), 4.5),
            (9, (10 ** 15, -10 ** 15), 0.0),
        )
        for family, payload, expected in examples:
            with self.subTest(skill=SKILLS[family], payload=payload):
                self.assertEqual(REFERENCES[family](payload), expected)
                self.assertEqual(_CANDIDATES[family][-1](payload), expected)


class SuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = build_suite(27, n_per_family=40)

    def test_reproducible_and_nonoverlapping(self):
        again = build_suite(27, n_per_family=40)
        self.assertEqual(self.suite.initial, again.initial)
        self.assertEqual(self.suite.variants, again.variants)
        identities, case_ids = set(), set()
        for split in SPLITS:
            cases = self.suite.cases(split)
            self.assertEqual(cases, again.cases(split))
            self.assertEqual(len(cases), 40 * len(SKILLS))
            for case in cases:
                identity = payload_id(case.family, case.payload)
                self.assertNotIn(identity, identities)
                self.assertNotIn(case.case_id, case_ids)
                identities.add(identity)
                case_ids.add(case.case_id)

    def test_all_variants_are_executable_with_distinct_behavior(self):
        all_cases = [case for split in SPLITS for case in self.suite.cases(split)]
        for family, functions in enumerate(self.suite._implementations):
            cases = [case for case in all_cases if case.family == family]
            profiles = []
            for index, function in enumerate(functions):
                library = list(self.suite.initial)
                library[family] = index
                observed = self.suite.evaluate(tuple(library), cases)
                expected = [int(function(case.payload) == case.expected) for case in cases]
                self.assertEqual(observed, expected)
                self.assertTrue(all(score in (0, 1) for score in observed))
                profiles.append(tuple(observed))
            self.assertIn((1,) * len(cases), profiles, SKILLS[family])
            self.assertGreater(len(set(profiles)), 1, SKILLS[family])

    def test_disabling_uses_real_fallback_only_for_that_skill(self):
        cases = self.suite.cases("train")
        normal = self.suite.evaluate(self.suite.initial, cases)
        for family in range(len(SKILLS)):
            ablated = self.suite.evaluate(self.suite.initial, cases, disabled=family)
            for i, case in enumerate(cases):
                expected = int(_FALLBACKS[family](case.payload) == case.expected) if case.family == family else normal[i]
                self.assertEqual(ablated[i], expected)

    def test_shuffle_and_initialization_change_with_seed(self):
        suites = [build_suite(seed, n_per_family=2) for seed in range(5)]
        self.assertGreater(len({suite.initial for suite in suites}), 1)
        orderings = {tuple(fn.__name__ for fn in suite._implementations[0]) for suite in suites}
        self.assertGreater(len(orderings), 1)

    def test_single_skill_edit_is_local(self):
        cases = self.suite.cases("train")
        initial = self.suite.evaluate(self.suite.initial, cases)
        changed = list(self.suite.initial)
        changed[3] = (changed[3] + 1) % len(self.suite.variants[3])
        edited = self.suite.evaluate(tuple(changed), cases)
        self.assertEqual([a for a, c in zip(initial, cases) if c.family != 3],
                         [a for a, c in zip(edited, cases) if c.family != 3])

    def test_validation(self):
        with self.assertRaises(ValueError):
            build_suite(0, 0)
        with self.assertRaises(ValueError):
            self.suite.cases("validation")
        with self.assertRaises(ValueError):
            self.suite.evaluate((), [])
        with self.assertRaises(ValueError):
            self.suite.evaluate(self.suite.initial, [], disabled=10)


if __name__ == "__main__":
    unittest.main()
