# -*- coding: utf-8 -*-
import unittest

import main


class MainFixedTasksTest(unittest.TestCase):
    def test_problem1_uses_fixed_first_15_task_ids(self):
        self.assertEqual(main.TASK_IDS, list(range(1, 16)))
        self.assertFalse(hasattr(main, "RANDOM_SEED"))
        self.assertFalse(hasattr(main, "NUM_RANDOM_TASKS"))


if __name__ == "__main__":
    unittest.main()
