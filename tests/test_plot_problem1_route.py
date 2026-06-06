# -*- coding: utf-8 -*-
from pathlib import Path
import math
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.figure
import matplotlib.pyplot as plt

from src.problem1 import plot_route as plot_problem1_route
from src.problem1.solve import run_problem1


class PlotProblem1RouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run_problem1()

    def test_load_route_data_uses_chinese_route_columns(self):
        route_df, route_nodes = plot_problem1_route.load_route_data()

        self.assertEqual(route_nodes, [0, 13, 2, 15, 14, 6, 5, 8, 7, 11, 10, 1, 9, 3, 12, 4, 0])
        self.assertEqual(int(route_df["本段飞行转场时间"].sum()), 29)
        self.assertEqual(int(route_df["累计飞行转场时间"].iloc[-1]), 29)

    def test_build_bar_data_marks_longest_transfer_segment(self):
        route_df, _ = plot_problem1_route.load_route_data()
        bar_df = plot_problem1_route.build_bar_data(route_df)

        self.assertEqual(len(bar_df), 16)
        longest = bar_df.loc[bar_df["is_longest"]].iloc[0]
        self.assertEqual(longest["segment"], "14→6")
        self.assertEqual(int(longest["本段飞行转场时间"]), 3)

    def test_transfer_time_bar_uses_title_font_size_for_all_labels(self):
        route_df, _ = plot_problem1_route.load_route_data()

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.object(matplotlib.figure.Figure, "savefig"), patch.object(plt, "close"):
                plot_problem1_route.draw_transfer_time_bar(route_df, output_dir=Path(tmp_dir))
                fig = plt.gcf()

        ax = fig.axes[0]
        expected_font_size = 15
        text_artists = ax.texts + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]
        self.assertGreater(len(text_artists), 0)
        for text_artist in text_artists:
            self.assertEqual(text_artist.get_fontsize(), expected_font_size)
        plt.close(fig)

    def test_build_held_karp_iteration_data_counts_layer_states(self):
        iteration_df = plot_problem1_route.build_held_karp_iteration_data(15)

        self.assertEqual(len(iteration_df), 15)
        self.assertEqual(int(iteration_df.loc[iteration_df["k"] == 1, "state_count"].iloc[0]), 15)
        self.assertEqual(int(iteration_df.loc[iteration_df["k"] == 15, "state_count"].iloc[0]), 15)
        self.assertEqual(int(iteration_df.loc[iteration_df["k"] == 8, "state_count"].iloc[0]), 51480)
        self.assertEqual(
            int(iteration_df["cumulative_state_count"].iloc[-1]),
            int(iteration_df["state_count"].sum()),
        )

    def test_network_layout_uses_one_position_for_depot(self):
        _, route_nodes = plot_problem1_route.load_route_data()
        positions = plot_problem1_route.build_node_positions(route_nodes)

        self.assertEqual(len(positions), 16)
        self.assertIn(0, positions)
        self.assertEqual(len({node for node in route_nodes}), 16)

    def test_network_layout_uses_smaller_ring_with_original_node_size_ratio(self):
        route_df, route_nodes = plot_problem1_route.load_route_data()
        positions = plot_problem1_route.build_node_positions(route_nodes)

        for x, y in positions.values():
            self.assertAlmostEqual(math.hypot(x, y), 0.86)

        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.object(matplotlib.figure.Figure, "savefig"), patch.object(plt, "close"):
                plot_problem1_route.draw_route_network(route_df, route_nodes, output_dir=Path(tmp_dir))
                fig = plt.gcf()

        ax = fig.axes[0]
        self.assertEqual(tuple(fig.get_size_inches()), (6.8, 5.8))
        self.assertEqual(ax.get_xlim(), (-1.08, 1.08))
        self.assertEqual(ax.get_ylim(), (-1.08, 1.08))

        node_collections = [collection for collection in ax.collections if len(collection.get_offsets()) == 1]
        node_sizes = [int(collection.get_sizes()[0]) for collection in node_collections]
        self.assertIn(598, node_sizes)
        self.assertEqual(node_sizes.count(414), 15)

        node_labels = {str(node) for node in set(route_nodes) if node != 0}
        node_label_artists = [text for text in ax.texts if text.get_text() in node_labels and text.get_fontweight() == "bold"]
        self.assertEqual(len(node_label_artists), 15)
        for text_artist in node_label_artists:
            self.assertEqual(text_artist.get_fontsize(), 9.5)

        self.assertEqual(ax._left_title.get_fontsize(), 15)
        axis_note_artists = [text for text in ax.texts if text.get_transform() == ax.transAxes]
        self.assertEqual(len(axis_note_artists), 2)
        for text_artist in axis_note_artists:
            self.assertEqual(text_artist.get_fontsize(), 15)
        plt.close(fig)

    def test_network_arrows_use_straight_connections(self):
        self.assertEqual(plot_problem1_route.ARROW_CONNECTION_STYLE, "arc3,rad=0.0")

    def test_network_visit_order_labels_are_hidden(self):
        self.assertFalse(plot_problem1_route.SHOW_VISIT_ORDER_LABELS)

    def test_uses_requested_nature_pastel_palette(self):
        self.assertEqual(plot_problem1_route.NETWORK_TITLE, "前15个任务点TSP最优巡检路径网络图")
        self.assertEqual(plot_problem1_route.NATURE_COLORS, ["#92B1D9", "#C1D8E9", "#DBDDEF", "#F6C8B6", "#D4D4D4"])
        self.assertEqual(plot_problem1_route.NETWORK_ARROW_COLOR, "#92B1D9")
        self.assertEqual(plot_problem1_route.PALETTE["bar"], "#92B1D9")
        self.assertEqual(plot_problem1_route.PALETTE["task"], "#C1D8E9")
        self.assertEqual(plot_problem1_route.PALETTE["depot"], "#F6C8B6")
        self.assertEqual(plot_problem1_route.PALETTE["bar_longest"], "#F6C8B6")
        self.assertEqual(plot_problem1_route.PALETTE["grid"], "#D4D4D4")

    def test_generate_figures_returns_expected_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            outputs = plot_problem1_route.generate_figures(output_dir=Path(tmp_dir))

            expected_names = {
                "problem1_tsp_route_network.png",
                "problem1_tsp_route_network.svg",
                "problem1_transfer_time_bar.png",
                "problem1_transfer_time_bar.svg",
                "problem1_held_karp_iteration_states.png",
                "problem1_held_karp_iteration_states.svg",
            }
            self.assertEqual({Path(path).name for path in outputs["outputs"]}, expected_names)
            self.assertEqual(outputs["route_node_count"], 17)
            self.assertEqual(outputs["network_node_count"], 16)
            self.assertEqual(outputs["segment_count"], 16)
            self.assertEqual(outputs["total_transfer_time"], 29)
            self.assertEqual(outputs["dp_iteration_layer_count"], 15)
            self.assertEqual(outputs["dp_iteration_total_states"], 245760)
            for output_path in outputs["outputs"]:
                self.assertTrue(Path(output_path).is_file())
                self.assertGreater(Path(output_path).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
