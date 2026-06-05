# -*- coding: utf-8 -*-
import unittest

import main
from src.problem1.solve import TASK_IDS


class MainFixedTasksTest(unittest.TestCase):
    def test_problem1_uses_fixed_first_15_task_ids(self):
        self.assertEqual(TASK_IDS, list(range(1, 16)))
        self.assertFalse(hasattr(main, "RANDOM_SEED"))
        self.assertFalse(hasattr(main, "NUM_RANDOM_TASKS"))

    def test_main_registers_problem_runners_without_exposing_problem_internals(self):
        self.assertIn("problem1", main.RUNNERS)
        self.assertNotIn("TASK_IDS", main.__dict__)
        self.assertNotIn("DEPOT_ID", main.__dict__)
        self.assertNotIn("select_fixed_tasks", main.__dict__)

    def test_default_target_runs_problem1(self):
        self.assertEqual(main.DEFAULT_TARGET, "problem1")


if __name__ == "__main__":
    unittest.main()
