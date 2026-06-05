# -*- coding: utf-8 -*-
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import plot_travel_time_topology


class PlotTravelTimeTopologyTest(unittest.TestCase):
    def test_load_data_reads_only_travel_time_matrix(self):
        matrix = plot_travel_time_topology.load_data()

        self.assertEqual(matrix.shape, (51, 51))
        self.assertEqual(list(matrix.index), list(range(51)))
        self.assertEqual(list(matrix.columns), list(range(51)))

    def test_build_topology_keeps_51_nodes_and_edge_classes(self):
        matrix = plot_travel_time_topology.load_data()
        graph = plot_travel_time_topology.build_topology(matrix, adjacency_time=1)
        edge_classes = {data["edge_class"] for _, _, data in graph.edges(data=True)}

        self.assertEqual(graph.number_of_nodes(), 51)
        self.assertEqual(plot_travel_time_topology.nx.number_connected_components(graph), 1)
        self.assertIn("adjacent", edge_classes)

    def test_requested_nature_palette_is_used(self):
        self.assertEqual(
            plot_travel_time_topology.NATURE_COLORS,
            ["#92B1D9", "#C1D8E9", "#DBDDEF", "#F6C8B6", "#D4D4D4"],
        )
        self.assertEqual(plot_travel_time_topology.PALETTE["adjacent_edge"], "#92B1D9")
        self.assertEqual(plot_travel_time_topology.PALETTE["task_node"], "#C1D8E9")
        self.assertEqual(plot_travel_time_topology.PALETTE["depot_node"], "#F6C8B6")
        self.assertEqual(plot_travel_time_topology.PALETTE["bridge_edge"], "#DBDDEF")
        self.assertEqual(plot_travel_time_topology.PALETTE["node_edge"], "#D4D4D4")

    def test_topology_text_labels_are_chinese(self):
        self.assertEqual(plot_travel_time_topology.TOPOLOGY_TITLE, "51节点旅行时间拓扑图")
        self.assertEqual(plot_travel_time_topology.LABEL_ADJACENT_EDGE, "旅行时间 = 1")
        self.assertEqual(plot_travel_time_topology.LABEL_BRIDGE_EDGE, "MST连通桥接边")
        self.assertEqual(plot_travel_time_topology.LABEL_DEPOT, "基站 0")
        self.assertEqual(plot_travel_time_topology.LABEL_TASK_NODE, "任务节点")

    def test_legend_spacing_prevents_lower_left_overlap(self):
        self.assertGreaterEqual(plot_travel_time_topology.LEGEND_LABEL_SPACING, 1.05)
        self.assertLessEqual(plot_travel_time_topology.LEGEND_DEPOT_MARKER_SIZE, 170)
        self.assertLessEqual(plot_travel_time_topology.LEGEND_TASK_MARKER_SIZE, 110)

    def test_draw_topology_outputs_figures_and_edge_table(self):
        matrix = plot_travel_time_topology.load_data()
        graph = plot_travel_time_topology.build_topology(matrix, adjacency_time=1)
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            result = plot_travel_time_topology.draw_topology(
                graph,
                fig_dir=tmp_path / "figures",
                table_dir=tmp_path / "tables",
            )

            self.assertEqual(result["nodes"], 51)
            self.assertEqual(result["components"], 1)
            self.assertEqual({Path(path).suffix for path in result["outputs"]}, {".svg", ".pdf", ".png", ".tiff"})
            edge_table = Path(result["edge_table"])
            self.assertTrue(edge_table.is_file())
            header = edge_table.read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(header, "source,target,travel_time,edge_class")
            for output_path in result["outputs"]:
                self.assertTrue(Path(output_path).is_file())
                self.assertGreater(Path(output_path).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
