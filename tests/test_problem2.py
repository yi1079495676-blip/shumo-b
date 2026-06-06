# -*- coding: utf-8 -*-
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.problem2.solve import (
    DEPOT_ID,
    LATE_PENALTY_WEIGHT,
    EARLY_PENALTY_WEIGHT,
    build_problem2_topology,
    evaluate_route,
    improve_route_2opt,
    run_problem2,
    time_window_penalty,
)


class Problem2SolveTest(unittest.TestCase):
    def test_time_window_penalty_uses_problem_weights(self):
        self.assertEqual(time_window_penalty(start_time=10, window_start=15, window_end=25), 250)
        self.assertEqual(time_window_penalty(start_time=50, window_start=35, window_end=45), 500)
        self.assertEqual(EARLY_PENALTY_WEIGHT, 10)
        self.assertEqual(LATE_PENALTY_WEIGHT, 20)

    def test_route_evaluation_uses_immediate_response_without_waiting(self):
        matrix = pd.DataFrame(
            [[0, 10, 99], [99, 0, 3], [99, 99, 0]],
            index=[0, 1, 2],
            columns=[0, 1, 2],
        )
        attrs = pd.DataFrame(
            [
                {"节点ID": 1, "开始执行任务时间下界": 0, "开始执行任务上界": 30, "巡检驻留时间": 5},
                {"节点ID": 2, "开始执行任务时间下界": 0, "开始执行任务上界": 30, "巡检驻留时间": 7},
            ]
        ).set_index("节点ID")

        evaluation = evaluate_route([DEPOT_ID, 1, 2, DEPOT_ID], matrix, attrs)
        schedule = evaluation["schedule"]

        self.assertEqual(int(schedule.loc[schedule["任务点"] == 1, "开始执行时间"].iloc[0]), 10)
        self.assertEqual(int(schedule.loc[schedule["任务点"] == 2, "开始执行时间"].iloc[0]), 18)

    def test_two_opt_accepts_better_objective_even_if_travel_time_increases(self):
        matrix = pd.DataFrame(
            [
                [0, 1, 5],
                [1, 0, 1],
                [10, 10, 0],
            ],
            index=[0, 1, 2],
            columns=[0, 1, 2],
        )
        attrs = pd.DataFrame(
            [
                {"节点ID": 1, "开始执行任务时间下界": 20, "开始执行任务上界": 30, "巡检驻留时间": 0},
                {"节点ID": 2, "开始执行任务时间下界": 1, "开始执行任务上界": 10, "巡检驻留时间": 0},
            ]
        ).set_index("节点ID")

        improved_route, improved_evaluation = improve_route_2opt([DEPOT_ID, 1, 2, DEPOT_ID], matrix, attrs)

        self.assertEqual(improved_route, [DEPOT_ID, 2, 1, DEPOT_ID])
        self.assertGreater(
            evaluate_route([DEPOT_ID, 2, 1, DEPOT_ID], matrix, attrs)["total_travel_time"],
            evaluate_route([DEPOT_ID, 1, 2, DEPOT_ID], matrix, attrs)["total_travel_time"],
        )
        self.assertLess(
            improved_evaluation["objective_value"],
            evaluate_route([DEPOT_ID, 1, 2, DEPOT_ID], matrix, attrs)["objective_value"],
        )

    def test_problem2_topology_keeps_only_depot_and_first_15_tasks(self):
        matrix = pd.DataFrame(2, index=list(range(16)), columns=list(range(16)))
        for node in range(16):
            matrix.loc[node, node] = 0
        matrix.loc[0, 1] = 1
        matrix.loc[1, 0] = 1

        graph = build_problem2_topology(matrix, node_ids=range(16))

        self.assertEqual(set(graph.nodes), set(range(16)))
        self.assertEqual(graph.number_of_nodes(), 16)
        self.assertTrue(all(node <= 15 for node in graph.nodes))
        self.assertIn((0, 1), {tuple(sorted(edge)) for edge in graph.edges})

    def test_route_comparison_uses_front15_labels_and_topology_annotation(self):
        from src.problem2.solve import draw_route_comparison

        matrix = pd.DataFrame(2, index=list(range(16)), columns=list(range(16)))
        for node in range(16):
            matrix.loc[node, node] = 0
        matrix.loc[0, 1] = 1
        matrix.loc[1, 0] = 1
        evaluation = {"total_travel_time": 3, "total_time_window_penalty": 20}

        with tempfile.TemporaryDirectory() as tmp_dir:
            outputs = draw_route_comparison(
                [0, 1, 2, 0],
                [0, 2, 1, 0],
                evaluation,
                evaluation,
                Path(tmp_dir),
                time_matrix=matrix,
            )

            svg_text = Path([path for path in outputs if Path(path).suffix == ".svg"][0]).read_text(encoding="utf-8")
            self.assertIn("前15点最短转场路径", svg_text)
            self.assertIn("前15点时间窗惩罚路径", svg_text)
            self.assertIn("注：拓扑邻近边", svg_text)
            self.assertNotIn("问题1：", svg_text)
            self.assertNotIn("问题2：", svg_text)

    def test_run_problem2_writes_tables_models_and_figures(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            result = run_problem2(output_root=Path(tmp_dir) / "outputs", random_starts=30, seed=7)

            self.assertEqual(result["route"][0], DEPOT_ID)
            self.assertEqual(result["route"][-1], DEPOT_ID)
            self.assertEqual(sorted(result["route"][1:-1]), list(range(1, 16)))
            self.assertGreater(result["objective_value"], 0)

            expected_files = [
                "problem2/tables/route.csv",
                "problem2/tables/task_schedule.csv",
                "problem2/tables/comparison.csv",
                "problem2/models/summary.json",
                "problem2/figures/problem2_route_comparison.png",
                "problem2/figures/problem2_route_comparison.svg",
                "problem2/figures/problem2_metric_comparison.png",
                "problem2/figures/problem2_metric_comparison.svg",
                "problem2/figures/problem2_route_network.png",
                "problem2/figures/problem2_route_network.svg",
                "problem2/figures/problem2_transfer_time_bar.png",
                "problem2/figures/problem2_transfer_time_bar.svg",
                "problem2/figures/problem2_shortest_route_penalty_gantt.png",
                "problem2/figures/problem2_shortest_route_penalty_gantt.svg",
                "problem2/figures/problem2_gantt.png",
                "problem2/figures/problem2_gantt.svg",
                "problem2/problem2_solution.docx",
            ]
            for relative_path in expected_files:
                output_path = Path(tmp_dir) / "outputs" / relative_path
                self.assertTrue(output_path.is_file(), relative_path)
                self.assertGreater(output_path.stat().st_size, 0, relative_path)

            comparison = pd.read_csv(Path(tmp_dir) / "outputs" / "problem2" / "tables" / "comparison.csv")
            self.assertEqual(set(comparison["方案"]), {"前15点最短转场路径", "前15点时间窗惩罚路径"})
            for column in ["总飞行转场时间", "总时间窗惩罚", "综合目标值"]:
                self.assertIn(column, comparison.columns)


if __name__ == "__main__":
    unittest.main()
