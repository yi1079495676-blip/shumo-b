# -*- coding: utf-8 -*-
from pathlib import Path
import tempfile
import unittest

from src.common import paths
from src.problem1.solve import run_problem1


class ProjectStructureTest(unittest.TestCase):
    def test_problem1_outputs_are_grouped_under_outputs_problem1(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / "outputs"
            result = run_problem1(output_root=output_root)

            self.assertEqual(result["selected_tasks"], list(range(1, 16)))
            self.assertEqual(result["best_cost"], 29)
            self.assertTrue((output_root / "problem1" / "tables" / "route.csv").is_file())
            self.assertTrue((output_root / "problem1" / "tables" / "time_matrix.csv").is_file())
            self.assertTrue((output_root / "problem1" / "models" / "summary.json").is_file())

    def test_common_paths_define_grouped_output_roots(self):
        self.assertEqual(paths.OUTPUT_ROOT.name, "outputs")
        self.assertEqual(paths.PROBLEM1_OUTPUT_DIR, paths.OUTPUT_ROOT / "problem1")
        self.assertEqual(paths.TOPOLOGY_OUTPUT_DIR, paths.OUTPUT_ROOT / "topology")


if __name__ == "__main__":
    unittest.main()
