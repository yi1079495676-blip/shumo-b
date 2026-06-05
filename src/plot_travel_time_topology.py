# -*- coding: utf-8 -*-
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.paths import ROOT, TOPOLOGY_OUTPUT_DIR

DATA_PATH = ROOT / "data_raw" / "附录1 参考算例.xlsx"
FIG_DIR = TOPOLOGY_OUTPUT_DIR / "figures"
TABLE_DIR = TOPOLOGY_OUTPUT_DIR / "tables"
OUT_BASE = FIG_DIR / "travel_time_topology"

TRAVEL_TIME_SHEET = "旅行时间矩阵"
NATURE_COLORS = ["#92B1D9", "#C1D8E9", "#DBDDEF", "#F6C8B6", "#D4D4D4"]
TOPOLOGY_TITLE = "51节点旅行时间拓扑图"
LABEL_ADJACENT_EDGE = "旅行时间 = 1"
LABEL_BRIDGE_EDGE = "MST连通桥接边"
LABEL_DEPOT = "基站 0"
LABEL_TASK_NODE = "任务节点"
LEGEND_LABEL_SPACING = 1.1
LEGEND_DEPOT_MARKER_SIZE = 150
LEGEND_TASK_MARKER_SIZE = 95


PALETTE = {
    "adjacent_edge": "#92B1D9",
    "task_node": "#C1D8E9",
    "bridge_edge": "#DBDDEF",
    "depot_node": "#F6C8B6",
    "node_edge": "#D4D4D4",
    "text": "#2B3033",
    "muted": "#6A747A",
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "Arial Unicode MS",
            "DejaVu Sans",
            "sans-serif",
        ],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.linewidth": 0.7,
        "axes.unicode_minus": False,
    }
)


def load_data(data_path=DATA_PATH):
    matrix = pd.read_excel(data_path, sheet_name=TRAVEL_TIME_SHEET, index_col=0)
    matrix.index = matrix.index.astype(int)
    matrix.columns = matrix.columns.astype(int)
    matrix = matrix.sort_index().sort_index(axis=1)
    return matrix.astype(float)


def build_topology(matrix, adjacency_time=1):
    nodes = list(matrix.index)
    full = nx.Graph()
    full.add_nodes_from(nodes)
    for i, u in enumerate(nodes):
        for v in nodes[i + 1 :]:
            travel_time = float(matrix.loc[u, v])
            full.add_edge(u, v, travel_time=travel_time, distance=travel_time)

    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    for u, v, data in full.edges(data=True):
        if data["travel_time"] <= adjacency_time:
            graph.add_edge(u, v, travel_time=data["travel_time"], edge_class="adjacent")

    mst = nx.minimum_spanning_tree(full, weight="distance")
    for u, v, data in mst.edges(data=True):
        if not nx.has_path(graph, u, v):
            graph.add_edge(u, v, travel_time=data["travel_time"], edge_class="mst_bridge")

    return graph


def save_edge_table(graph, table_dir=TABLE_DIR):
    rows = []
    for u, v, data in sorted(graph.edges(data=True)):
        rows.append(
            {
                "source": u,
                "target": v,
                "travel_time": data["travel_time"],
                "edge_class": data["edge_class"],
            }
        )
    table_dir = Path(table_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    edge_path = table_dir / "travel_time_topology_edges.csv"
    pd.DataFrame(rows).to_csv(edge_path, index=False, encoding="utf-8")
    return edge_path


def draw_topology(graph, fig_dir=FIG_DIR, table_dir=TABLE_DIR):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    edge_table = save_edge_table(graph, table_dir=table_dir)

    weights = {(u, v): 1.0 / max(data["travel_time"], 0.1) for u, v, data in graph.edges(data=True)}
    nx.set_edge_attributes(graph, weights, "layout_weight")
    pos = nx.spring_layout(graph, weight="layout_weight", seed=42, k=0.33, iterations=1200)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    adjacent_edges = [(u, v) for u, v, d in graph.edges(data=True) if d["edge_class"] == "adjacent"]
    bridge_edges = [(u, v) for u, v, d in graph.edges(data=True) if d["edge_class"] == "mst_bridge"]

    nx.draw_networkx_edges(
        graph,
        pos,
        edgelist=adjacent_edges,
        ax=ax,
        width=0.8,
        edge_color=PALETTE["adjacent_edge"],
        alpha=0.72,
    )
    if bridge_edges:
        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=bridge_edges,
            ax=ax,
            width=1.0,
            edge_color=PALETTE["bridge_edge"],
            style="dashed",
            alpha=0.95,
        )

    task_nodes = [node for node in graph.nodes if node != 0]
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=task_nodes,
        node_size=122,
        node_color=PALETTE["task_node"],
        edgecolors=PALETTE["node_edge"],
        linewidths=0.55,
        ax=ax,
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=[0],
        node_size=210,
        node_color=PALETTE["depot_node"],
        edgecolors=PALETTE["node_edge"],
        linewidths=0.8,
        ax=ax,
    )

    labels = {node: str(node) for node in graph.nodes}
    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=5.8, font_color=PALETTE["text"], ax=ax)

    ax.plot([], [], color=PALETTE["adjacent_edge"], lw=0.8, alpha=0.72, label=LABEL_ADJACENT_EDGE)
    if bridge_edges:
        ax.plot([], [], color=PALETTE["bridge_edge"], lw=1.0, ls="--", label=LABEL_BRIDGE_EDGE)
    ax.scatter(
        [],
        [],
        s=LEGEND_DEPOT_MARKER_SIZE,
        c=PALETTE["depot_node"],
        edgecolors=PALETTE["node_edge"],
        linewidths=0.8,
        label=LABEL_DEPOT,
    )
    ax.scatter(
        [],
        [],
        s=LEGEND_TASK_MARKER_SIZE,
        c=PALETTE["task_node"],
        edgecolors=PALETTE["node_edge"],
        linewidths=0.55,
        label=LABEL_TASK_NODE,
    )

    legend = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        frameon=False,
        handlelength=1.8,
        labelspacing=LEGEND_LABEL_SPACING,
        handletextpad=0.9,
        borderpad=0.15,
    )
    for text in legend.get_texts():
        text.set_fontsize(6.3)
        text.set_color(PALETTE["muted"])

    ax.set_title(TOPOLOGY_TITLE, loc="left", fontsize=9.2, weight="bold", color=PALETTE["text"])
    ax.text(
        0.0,
        0.985,
        f"{graph.number_of_nodes()}个节点；{len(adjacent_edges)}条近邻边"
        + (f"；{len(bridge_edges)}条连通桥接边" if bridge_edges else ""),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color=PALETTE["muted"],
    )

    ax.margins(0.08)
    ax.set_axis_off()

    out_base = fig_dir / OUT_BASE.name
    outputs = []
    for suffix, kwargs in [(".svg", {}), (".pdf", {}), (".png", {"dpi": 600}), (".tiff", {"dpi": 600})]:
        path = out_base.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)

    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "components": nx.number_connected_components(graph),
        "outputs": outputs,
        "edge_table": str(edge_table),
    }


def main():
    matrix = load_data()
    graph = build_topology(matrix, adjacency_time=1)
    result = draw_topology(graph)
    print(result)


if __name__ == "__main__":
    main()
