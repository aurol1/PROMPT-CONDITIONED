"""Minimal IFEval interface for tests that exercise the experiment runner."""
from types import SimpleNamespace
from unittest.mock import patch


TEST_SEED = 731
use_test_seed = patch("experiment_settings._settings", new=lambda: {"default": TEST_SEED})


def evaluator():
    def check(inp, mapping):
        flag = mapping[inp.prompt] == "PASS"
        return SimpleNamespace(follow_all_instructions=flag, follow_instruction_list=[flag])

    return SimpleNamespace(InputExample=SimpleNamespace,
                           test_instruction_following_strict=check,
                           test_instruction_following_loose=check)
