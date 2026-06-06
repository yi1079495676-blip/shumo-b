# -*- coding: utf-8 -*-
from pathlib import Path
import math
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.paths import PROBLEM1_OUTPUT_DIR


TABLE_DIR = PROBLEM1_OUTPUT_DIR / "tables"
FIG_DIR = PROBLEM1_OUTPUT_DIR / "figures"
ROUTE_PATH = TABLE_DIR / "route.csv"

NETWORK_BASE = "problem1_tsp_route_network"
BAR_BASE = "problem1_transfer_time_bar"
DP_ITERATION_BASE = "problem1_held_karp_iteration_states"
BAR_FONT_SIZE = 15
NETWORK_LAYOUT_RADIUS = 0.86
NETWORK_FIG_SIZE = (6.8, 5.8)
NETWORK_AXIS_LIMIT = 1.08
NETWORK_TEXT_FONT_SIZE = 15
NETWORK_RING_FONT_SIZE = 9.5
NETWORK_DEPOT_NODE_BASE_SIZE = 520
NETWORK_TASK_NODE_BASE_SIZE = 360
NETWORK_NODE_SIZE_SCALE = 1.15

NATURE_COLORS = ["#92B1D9", "#C1D8E9", "#DBDDEF", "#F6C8B6", "#D4D4D4"]
ARROW_CONNECTION_STYLE = "arc3,rad=0.0"
NETWORK_TITLE = "前15个任务点TSP最优巡检路径网络图"
NETWORK_ARROW_COLOR = "#92B1D9"
NETWORK_ARROW_WIDTH = 1.8
SHOW_VISIT_ORDER_LABELS = False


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
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


PALETTE = {
    "route": "#92B1D9",
    "route_light": "#DBDDEF",
    "depot": "#F6C8B6",
    "task": "#C1D8E9",
    "task_edge": "#D4D4D4",
    "text": "#2B3033",
    "muted": "#6A747A",
    "bar": "#92B1D9",
    "bar_longest": "#F6C8B6",
    "bar_edge": "#7F9FC8",
    "grid": "#D4D4D4",
}


REQUIRED_COLUMNS = [
    "序号",
    "起点",
    "终点",
    "本段飞行转场时间",
    "累计飞行转场时间",
]


def load_route_data(route_path=ROUTE_PATH):
    route_df = pd.read_csv(route_path, encoding="utf-8-sig")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in route_df.columns]
    if missing_columns:
        raise ValueError(f"路线表缺少必要字段: {', '.join(missing_columns)}")

    for column in REQUIRED_COLUMNS:
        route_df[column] = route_df[column].astype(int)

    route_nodes = [int(route_df.iloc[0]["起点"])]
    route_nodes.extend(route_df["终点"].astype(int).tolist())
    return route_df, route_nodes


def build_bar_data(route_df):
    bar_df = route_df.copy()
    bar_df["segment"] = bar_df["起点"].astype(str) + "→" + bar_df["终点"].astype(str)
    max_time = bar_df["本段飞行转场时间"].max()
    bar_df["is_longest"] = bar_df["本段飞行转场时间"] == max_time
    return bar_df


def build_node_positions(route_nodes):
    ordered_unique_nodes = list(dict.fromkeys(route_nodes))
    count = len(ordered_unique_nodes)
    radius = NETWORK_LAYOUT_RADIUS
    positions = {}
    for index, node in enumerate(ordered_unique_nodes):
        angle = math.pi / 2 - 2 * math.pi * index / count
        positions[node] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


def build_held_karp_iteration_data(task_count=15):
    records = []
    cumulative_state_count = 0

    for k in range(1, task_count + 1):
        combination_count = math.comb(task_count, k)
        state_count = combination_count * k
        cumulative_state_count += state_count
        records.append(
            {
                "k": k,
                "combination_count": combination_count,
                "state_count": state_count,
                "cumulative_state_count": cumulative_state_count,
            }
        )

    return pd.DataFrame(records)


def _draw_arrow(ax, start, end, color, width, alpha=1.0, zorder=3):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=width,
        color=color,
        alpha=alpha,
        shrinkA=15,
        shrinkB=15,
        connectionstyle=ARROW_CONNECTION_STYLE,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_route_network(route_df, route_nodes, output_dir=FIG_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_time = int(route_df["累计飞行转场时间"].iloc[-1])
    positions = build_node_positions(route_nodes)

    fig, ax = plt.subplots(figsize=NETWORK_FIG_SIZE, constrained_layout=True)
    ax.set_aspect("equal")

    for _, row in route_df.iterrows():
        start_node = int(row["起点"])
        end_node = int(row["终点"])
        start = positions[start_node]
        end = positions[end_node]
        _draw_arrow(ax, start, end, NETWORK_ARROW_COLOR, NETWORK_ARROW_WIDTH, zorder=4)

        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        ax.text(
            mid_x,
            mid_y,
            str(int(row["本段飞行转场时间"])),
            ha="center",
            va="center",
            fontsize=NETWORK_RING_FONT_SIZE,
            color=PALETTE["text"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
            zorder=8,
        )

    visit_labels = {node: f"#{index}" for index, node in enumerate(route_nodes[:-1])}
    visit_labels[0] = "#0/#16"

    for node in dict.fromkeys(route_nodes):
        x, y = positions[node]
        is_depot_visit = node == 0
        facecolor = PALETTE["depot"] if is_depot_visit else PALETTE["task"]
        label = "0\n基站" if is_depot_visit else str(node)

        ax.scatter(
            [x],
            [y],
            s=round((NETWORK_DEPOT_NODE_BASE_SIZE if is_depot_visit else NETWORK_TASK_NODE_BASE_SIZE) * NETWORK_NODE_SIZE_SCALE),
            color=facecolor,
            edgecolors=PALETTE["task_edge"],
            linewidths=1.0,
            zorder=7,
        )
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=NETWORK_RING_FONT_SIZE,
            color=PALETTE["text"],
            weight="bold",
            zorder=9,
        )

        if SHOW_VISIT_ORDER_LABELS:
            ax.text(
                x,
                y - 0.115,
                visit_labels[node],
                ha="center",
                va="center",
                fontsize=6.5,
                color=PALETTE["muted"],
                zorder=9,
            )

    ax.set_title(NETWORK_TITLE, loc="left", fontsize=NETWORK_TEXT_FONT_SIZE, weight="bold", color=PALETTE["text"])
    ax.text(
        0.0,
        0.965,
        f"固定任务点1~15；16个转场段；总飞行转场时间 = {total_time}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=NETWORK_TEXT_FONT_SIZE,
        color=PALETTE["muted"],
    )
    ax.text(
        1.0,
        0.02,
        "节点内为巡检点编号；边上数字为本段飞行转场时间。",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=NETWORK_TEXT_FONT_SIZE,
        color=PALETTE["muted"],
    )

    ax.set_xlim(-NETWORK_AXIS_LIMIT, NETWORK_AXIS_LIMIT)
    ax.set_ylim(-NETWORK_AXIS_LIMIT, NETWORK_AXIS_LIMIT)
    ax.axis("off")

    outputs = []
    for suffix, kwargs in [(".png", {"dpi": 600}), (".svg", {})]:
        path = output_dir / f"{NETWORK_BASE}{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def draw_transfer_time_bar(route_df, output_dir=FIG_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bar_df = build_bar_data(route_df)
    total_time = int(bar_df["本段飞行转场时间"].sum())
    colors = [PALETTE["bar_longest"] if is_longest else PALETTE["bar"] for is_longest in bar_df["is_longest"]]

    fig_height = max(5.4, 0.34 * len(bar_df) + 1.8)
    fig, ax = plt.subplots(figsize=(8.4, fig_height))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.08)

    y_positions = list(range(len(bar_df)))
    bars = ax.barh(
        y_positions,
        bar_df["本段飞行转场时间"],
        color=colors,
        edgecolor=PALETTE["bar_edge"],
        linewidth=0.6,
        height=0.62,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(bar_df["segment"], fontsize=BAR_FONT_SIZE)
    ax.invert_yaxis()
    ax.set_xlabel("本段飞行转场时间", fontsize=BAR_FONT_SIZE)
    ax.set_ylabel("转场段", fontsize=BAR_FONT_SIZE)
    ax.text(
        0.0,
        1.105,
        "前15个任务点各转场段飞行时间柱状图",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=BAR_FONT_SIZE,
        weight="bold",
        color=PALETTE["text"],
    )
    ax.text(
        0.0,
        1.055,
        f"共{len(bar_df)}段；总飞行转场时间 = {total_time}；浅橙色表示最长转场段",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=BAR_FONT_SIZE,
        color=PALETTE["muted"],
    )

    max_time = int(bar_df["本段飞行转场时间"].max())
    ax.set_xlim(0, max_time + 1.6)
    ax.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["text"])
    ax.spines["bottom"].set_color(PALETTE["text"])
    ax.tick_params(axis="both", colors=PALETTE["text"], labelsize=BAR_FONT_SIZE)

    for bar, (_, row) in zip(bars, bar_df.iterrows()):
        value = int(row["本段飞行转场时间"])
        cumulative = int(row["累计飞行转场时间"])
        ax.text(
            value + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{value}  累计{cumulative}",
            ha="left",
            va="center",
            fontsize=BAR_FONT_SIZE,
            color=PALETTE["text"],
        )

    outputs = []
    for suffix, kwargs in [(".png", {"dpi": 600}), (".svg", {})]:
        path = output_dir / f"{BAR_BASE}{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def draw_held_karp_iteration_chart(task_count=15, output_dir=FIG_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    iteration_df = build_held_karp_iteration_data(task_count)

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    fig.subplots_adjust(left=0.11, right=0.88, top=0.82, bottom=0.13)

    bars = ax.bar(
        iteration_df["k"],
        iteration_df["state_count"],
        color=PALETTE["bar"],
        edgecolor=PALETTE["bar_edge"],
        linewidth=0.7,
        width=0.68,
        label="第k层状态数",
        zorder=3,
    )

    ax_cumulative = ax.twinx()
    ax_cumulative.plot(
        iteration_df["k"],
        iteration_df["cumulative_state_count"],
        color=PALETTE["bar_longest"],
        linewidth=2.0,
        marker="o",
        markersize=4.8,
        label="累计状态数",
        zorder=4,
    )

    ax.set_xticks(iteration_df["k"])
    ax.set_xlabel("已访问任务点子集规模 k", fontsize=10)
    ax.set_ylabel(f"第k层状态数 C({task_count},k) x k", fontsize=10)
    ax_cumulative.set_ylabel("累计状态数", fontsize=10)

    ax.text(
        0.0,
        1.15,
        "Held-Karp动态规划中间迭代状态数",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
        weight="bold",
        color=PALETTE["text"],
    )
    ax.text(
        0.0,
        1.085,
        f"{task_count}个任务点；第k层状态数 = C({task_count}, k) x k",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color=PALETTE["muted"],
    )

    max_row = iteration_df.loc[iteration_df["state_count"].idxmax()]
    ax.text(
        int(max_row["k"]),
        int(max_row["state_count"]) + int(iteration_df["state_count"].max() * 0.035),
        f"峰值 {int(max_row['state_count'])}",
        ha="center",
        va="bottom",
        fontsize=8,
        color=PALETTE["text"],
    )

    ax.yaxis.grid(True, color=PALETTE["grid"], linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax_cumulative.spines["top"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["text"])
    ax.spines["bottom"].set_color(PALETTE["text"])
    ax_cumulative.spines["right"].set_color(PALETTE["text"])
    ax.tick_params(axis="both", colors=PALETTE["text"])
    ax_cumulative.tick_params(axis="y", colors=PALETTE["text"])

    handles = [bars, ax_cumulative.lines[0]]
    labels = [f"第k层状态数 C({task_count},k) x k", "累计状态数"]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False, fontsize=8.5)

    outputs = []
    for suffix, kwargs in [(".png", {"dpi": 600}), (".svg", {})]:
        path = output_dir / f"{DP_ITERATION_BASE}{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def generate_figures(route_path=ROUTE_PATH, output_dir=FIG_DIR):
    route_df, route_nodes = load_route_data(route_path)
    network_outputs = draw_route_network(route_df, route_nodes, output_dir=output_dir)
    bar_outputs = draw_transfer_time_bar(route_df, output_dir=output_dir)
    dp_iteration_df = build_held_karp_iteration_data(15)
    dp_iteration_outputs = draw_held_karp_iteration_chart(task_count=15, output_dir=output_dir)
    return {
        "route": " -> ".join(str(node) for node in route_nodes),
        "route_node_count": len(route_nodes),
        "network_node_count": len(set(route_nodes)),
        "segment_count": len(route_df),
        "total_transfer_time": int(route_df["累计飞行转场时间"].iloc[-1]),
        "dp_iteration_layer_count": len(dp_iteration_df),
        "dp_iteration_total_states": int(dp_iteration_df["cumulative_state_count"].iloc[-1]),
        "outputs": network_outputs + bar_outputs + dp_iteration_outputs,
    }


def main():
    result = generate_figures()
    print(result)


if __name__ == "__main__":
    main()
