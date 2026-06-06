# -*- coding: utf-8 -*-
from html import escape
from pathlib import Path
import math
import random
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch
import networkx as nx
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.io import read_time_matrix, write_json
from src.common.paths import EXCEL_PATH, OUTPUT_ROOT, PROBLEM1_OUTPUT_DIR, PROBLEM2_OUTPUT_DIR
from src.common.tsp import solve_tsp_dynamic_programming
from src.problem1.solve import DEPOT_ID, TASK_IDS, run_problem1


EARLY_PENALTY_WEIGHT = 10
LATE_PENALTY_WEIGHT = 20
RANDOM_STARTS = 500
RANDOM_SEED = 20260606
PROBLEM2_ROUTE_NETWORK_BASE = "problem2_route_network"
PROBLEM2_TRANSFER_TIME_BAR_BASE = "problem2_transfer_time_bar"

NATURE_COLORS = ["#92B1D9", "#C1D8E9", "#DBDDEF", "#F6C8B6", "#D4D4D4"]
PALETTE = {
    "adjacent_edge": "#92B1D9",
    "bridge_edge": "#DBDDEF",
    "problem1": "#92B1D9",
    "problem2": "#F6C8B6",
    "window": "#DBDDEF",
    "task": "#C1D8E9",
    "neutral": "#D4D4D4",
    "text": "#2B3033",
    "muted": "#6A747A",
    "grid": "#D4D4D4",
    "white": "#FFFFFF",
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
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _problem2_dirs(output_root):
    base_dir = Path(output_root) / "problem2"
    return {
        "base": base_dir,
        "tables": base_dir / "tables",
        "models": base_dir / "models",
        "figures": base_dir / "figures",
    }


def read_task_attributes(excel_path=EXCEL_PATH):
    attrs = pd.read_excel(excel_path, sheet_name=0)
    attrs = attrs.rename(columns=lambda value: str(value).strip())
    attrs["节点ID"] = attrs["节点ID"].astype(int)
    return attrs.set_index("节点ID")


def time_window_penalty(start_time, window_start, window_end):
    early = max(0, int(window_start) - int(start_time))
    late = max(0, int(start_time) - int(window_end))
    return EARLY_PENALTY_WEIGHT * early * early + LATE_PENALTY_WEIGHT * late * late


def _normalise_route(route):
    route = list(route)
    if route[0] != DEPOT_ID:
        route = [DEPOT_ID] + route
    if route[-1] != DEPOT_ID:
        route = route + [DEPOT_ID]
    return [int(node) for node in route]


def evaluate_route(route, time_matrix, task_attrs):
    route = _normalise_route(route)
    route_records = []
    schedule_records = []
    total_travel_time = 0
    current_time = 0

    for step, (from_node, to_node) in enumerate(zip(route[:-1], route[1:]), start=1):
        travel_time = int(time_matrix.loc[from_node, to_node])
        total_travel_time += travel_time
        current_time += travel_time
        route_records.append(
            {
                "序号": step,
                "起点": from_node,
                "终点": to_node,
                "飞行转场时间": travel_time,
                "累计飞行转场时间": total_travel_time,
            }
        )

        if to_node == DEPOT_ID:
            continue

        attr = task_attrs.loc[to_node]
        window_start = int(attr["开始执行任务时间下界"])
        window_end = int(attr["开始执行任务上界"])
        service_time = int(attr["巡检驻留时间"])
        early = max(0, window_start - current_time)
        late = max(0, current_time - window_end)
        penalty = time_window_penalty(current_time, window_start, window_end)
        status = "窗口内"
        if early:
            status = "早到"
        elif late:
            status = "晚到"
        schedule_records.append(
            {
                "访问序号": len(schedule_records) + 1,
                "任务点": to_node,
                "开始执行时间": current_time,
                "结束执行时间": current_time + service_time,
                "推荐开始下界": window_start,
                "推荐开始上界": window_end,
                "巡检驻留时间": service_time,
                "早到量": early,
                "晚到量": late,
                "时间窗惩罚": penalty,
                "状态": status,
            }
        )
        current_time += service_time

    route_df = pd.DataFrame(route_records)
    schedule_df = pd.DataFrame(schedule_records)
    total_penalty = int(schedule_df["时间窗惩罚"].sum()) if not schedule_df.empty else 0
    return {
        "route": route,
        "route_detail": route_df,
        "schedule": schedule_df,
        "total_travel_time": int(total_travel_time),
        "total_time_window_penalty": total_penalty,
        "objective_value": int(total_travel_time + total_penalty),
        "early_count": int((schedule_df["早到量"] > 0).sum()) if not schedule_df.empty else 0,
        "late_count": int((schedule_df["晚到量"] > 0).sum()) if not schedule_df.empty else 0,
        "on_time_count": int((schedule_df["时间窗惩罚"] == 0).sum()) if not schedule_df.empty else 0,
    }


def _build_fast_lookup(time_matrix, task_attrs):
    nodes = list(time_matrix.index)
    travel = {(int(i), int(j)): int(time_matrix.loc[i, j]) for i in nodes for j in nodes}
    service = {int(node): int(task_attrs.loc[node, "巡检驻留时间"]) for node in task_attrs.index}
    windows = {
        int(node): (int(task_attrs.loc[node, "开始执行任务时间下界"]), int(task_attrs.loc[node, "开始执行任务上界"]))
        for node in task_attrs.index
    }
    return travel, service, windows


def _evaluate_objective_fast(route, travel, service, windows):
    route = _normalise_route(route)
    total_travel_time = 0
    current_time = 0
    total_penalty = 0
    for from_node, to_node in zip(route[:-1], route[1:]):
        travel_time = travel[(from_node, to_node)]
        total_travel_time += travel_time
        current_time += travel_time
        if to_node == DEPOT_ID:
            continue
        window_start, window_end = windows[to_node]
        early = max(0, window_start - current_time)
        late = max(0, current_time - window_end)
        total_penalty += EARLY_PENALTY_WEIGHT * early * early + LATE_PENALTY_WEIGHT * late * late
        current_time += service[to_node]
    return total_travel_time + total_penalty


def improve_route_2opt(route, time_matrix, task_attrs):
    travel, service, windows = _build_fast_lookup(time_matrix, task_attrs)
    return _improve_route_2opt_with_lookup(route, time_matrix, task_attrs, travel, service, windows)


def _improve_route_2opt_with_lookup(route, time_matrix, task_attrs, travel, service, windows):
    best_route = _normalise_route(route)
    best_objective = _evaluate_objective_fast(best_route, travel, service, windows)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best_route) - 2):
            for k in range(i + 1, len(best_route) - 1):
                candidate = best_route[:i] + list(reversed(best_route[i : k + 1])) + best_route[k + 1 :]
                candidate_objective = _evaluate_objective_fast(candidate, travel, service, windows)
                if candidate_objective < best_objective:
                    best_route = candidate
                    best_objective = candidate_objective
                    improved = True
                    break
            if improved:
                break

    return best_route, evaluate_route(best_route, time_matrix, task_attrs)


def _perturb_tasks(tasks, rng):
    tasks = list(tasks)
    operation = rng.choice(["swap", "reverse", "insert"])
    if operation == "swap":
        i, j = rng.sample(range(len(tasks)), 2)
        tasks[i], tasks[j] = tasks[j], tasks[i]
    elif operation == "reverse":
        i, j = sorted(rng.sample(range(len(tasks)), 2))
        tasks[i : j + 1] = reversed(tasks[i : j + 1])
    else:
        i, j = rng.sample(range(len(tasks)), 2)
        node = tasks.pop(i)
        tasks.insert(j, node)
    return tasks


def _load_problem1_route(time_matrix, task_ids, output_root):
    route_path = Path(output_root) / "problem1" / "tables" / "route.csv"
    if not route_path.is_file() and output_root == OUTPUT_ROOT:
        run_problem1(output_root=output_root)
    if route_path.is_file():
        route_df = pd.read_csv(route_path, encoding="utf-8-sig")
        route = [int(route_df.iloc[0, 1])]
        route.extend(route_df.iloc[:, 2].astype(int).tolist())
        return route
    route, _ = solve_tsp_dynamic_programming(time_matrix, DEPOT_ID, task_ids)
    return route


def solve_problem2(time_matrix, task_attrs, task_ids=TASK_IDS, random_starts=RANDOM_STARTS, seed=RANDOM_SEED):
    rng = random.Random(seed)
    best_route = None
    best_eval = None
    travel, service, windows = _build_fast_lookup(time_matrix, task_attrs)

    initial_routes = [list(task_ids), sorted(task_ids, key=lambda node: int(task_attrs.loc[node, "开始执行任务时间下界"]))]
    for _ in range(max(0, int(random_starts))):
        tasks = list(task_ids)
        rng.shuffle(tasks)
        tasks = _perturb_tasks(tasks, rng)
        initial_routes.append(tasks)

    for tasks in initial_routes:
        route, evaluation = _improve_route_2opt_with_lookup([DEPOT_ID] + tasks + [DEPOT_ID], time_matrix, task_attrs, travel, service, windows)
        if best_eval is None or evaluation["objective_value"] < best_eval["objective_value"]:
            best_route = route
            best_eval = evaluation

    return best_route, best_eval


def _comparison_dataframe(problem1_eval, problem2_eval):
    rows = []
    for name, evaluation in [("前15点最短转场路径", problem1_eval), ("前15点时间窗惩罚路径", problem2_eval)]:
        rows.append(
            {
                "方案": name,
                "总飞行转场时间": evaluation["total_travel_time"],
                "飞行距离近似值": evaluation["total_travel_time"],
                "总时间窗惩罚": evaluation["total_time_window_penalty"],
                "综合目标值": evaluation["objective_value"],
                "早到任务数": evaluation["early_count"],
                "晚到任务数": evaluation["late_count"],
                "无惩罚任务数": evaluation["on_time_count"],
            }
        )
    return pd.DataFrame(rows)


def build_problem2_topology(time_matrix, node_ids=range(16), adjacency_time=1):
    nodes = [int(node) for node in node_ids]
    sub_matrix = time_matrix.loc[nodes, nodes]
    full = nx.Graph()
    full.add_nodes_from(nodes)
    for i, u in enumerate(nodes):
        for v in nodes[i + 1 :]:
            travel_time = float(sub_matrix.loc[u, v])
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


def build_problem2_topology_positions(graph):
    weights = {(u, v): 1.0 / max(data["travel_time"], 0.1) for u, v, data in graph.edges(data=True)}
    nx.set_edge_attributes(graph, weights, "layout_weight")
    return nx.spring_layout(graph, weight="layout_weight", seed=42, k=0.42, iterations=1200)


def _route_time_columns(route_df):
    segment_time_column = "飞行转场时间" if "飞行转场时间" in route_df.columns else "本段飞行转场时间"
    cumulative_time_column = "累计飞行转场时间"
    missing_columns = [
        column
        for column in ["序号", "起点", "终点", segment_time_column, cumulative_time_column]
        if column not in route_df.columns
    ]
    if missing_columns:
        raise ValueError(f"路线表缺少必要字段: {', '.join(missing_columns)}")
    return segment_time_column, cumulative_time_column


def build_problem2_node_positions(route_nodes):
    ordered_unique_nodes = list(dict.fromkeys(route_nodes))
    count = len(ordered_unique_nodes)
    radius = 1.0
    positions = {}
    for index, node in enumerate(ordered_unique_nodes):
        angle = math.pi / 2 - 2 * math.pi * index / count
        positions[node] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


def build_problem2_bar_data(route_df):
    segment_time_column, _ = _route_time_columns(route_df)
    bar_df = route_df.copy()
    bar_df["segment"] = bar_df["起点"].astype(str) + "→" + bar_df["终点"].astype(str)
    max_time = bar_df[segment_time_column].max()
    bar_df["is_longest"] = bar_df[segment_time_column] == max_time
    return bar_df


def draw_problem2_route_network(route_df, route_nodes, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    segment_time_column, cumulative_time_column = _route_time_columns(route_df)
    total_time = int(route_df[cumulative_time_column].iloc[-1])
    positions = build_problem2_node_positions(route_nodes)

    fig, ax = plt.subplots(figsize=(8.2, 7.0), constrained_layout=True)
    ax.set_aspect("equal")

    for _, row in route_df.iterrows():
        start_node = int(row["起点"])
        end_node = int(row["终点"])
        start = positions[start_node]
        end = positions[end_node]
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.8,
            color=PALETTE["problem2"],
            alpha=1.0,
            shrinkA=15,
            shrinkB=15,
            connectionstyle="arc3,rad=0.0",
            zorder=4,
        )
        ax.add_patch(arrow)

        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        ax.text(
            mid_x,
            mid_y,
            str(int(row[segment_time_column])),
            ha="center",
            va="center",
            fontsize=8,
            color=PALETTE["text"],
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
            zorder=8,
        )

    for node in dict.fromkeys(route_nodes):
        x, y = positions[node]
        is_depot = node == DEPOT_ID
        ax.scatter(
            [x],
            [y],
            s=520 if is_depot else 360,
            color=PALETTE["problem2"] if is_depot else PALETTE["task"],
            edgecolors=PALETTE["neutral"],
            linewidths=1.0,
            zorder=7,
        )
        ax.text(
            x,
            y,
            "0\n基站" if is_depot else str(node),
            ha="center",
            va="center",
            fontsize=8,
            color=PALETTE["text"],
            weight="bold",
            zorder=9,
        )

    ax.set_title("第二问时间窗惩罚路径巡检环形图", loc="left", fontsize=15, weight="bold", color=PALETTE["text"])
    ax.text(
        0.0,
        0.965,
        f"固定任务点1~15；{len(route_df)}个转场段；总飞行转场时间 = {total_time}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=PALETTE["muted"],
    )
    ax.text(
        1.0,
        0.02,
        "节点内为巡检点编号；边上数字为本段飞行转场时间。",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=PALETTE["muted"],
    )

    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")
    return _save_figure(fig, output_dir / PROBLEM2_ROUTE_NETWORK_BASE, formats=(".png", ".svg"))


def draw_problem2_transfer_time_bar(route_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    segment_time_column, cumulative_time_column = _route_time_columns(route_df)
    bar_df = build_problem2_bar_data(route_df)
    total_time = int(bar_df[segment_time_column].sum())
    colors = [PALETTE["problem2"] if is_longest else PALETTE["problem1"] for is_longest in bar_df["is_longest"]]

    fig_height = max(5.4, 0.34 * len(bar_df) + 1.8)
    fig, ax = plt.subplots(figsize=(8.4, fig_height))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.08)

    y_positions = list(range(len(bar_df)))
    bars = ax.barh(
        y_positions,
        bar_df[segment_time_column],
        color=colors,
        edgecolor="#7F9FC8",
        linewidth=0.6,
        height=0.62,
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(bar_df["segment"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("本段飞行转场时间", fontsize=10)
    ax.set_ylabel("转场段", fontsize=10)
    ax.text(
        0.0,
        1.105,
        "第二问各转场段消耗时间柱状图",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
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
        fontsize=9.5,
        color=PALETTE["muted"],
    )

    max_time = int(bar_df[segment_time_column].max())
    ax.set_xlim(0, max_time + 1.6)
    ax.xaxis.grid(True, color=PALETTE["grid"], linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["text"])
    ax.spines["bottom"].set_color(PALETTE["text"])
    ax.tick_params(axis="both", colors=PALETTE["text"])

    for bar, (_, row) in zip(bars, bar_df.iterrows()):
        value = int(row[segment_time_column])
        cumulative = int(row[cumulative_time_column])
        ax.text(
            value + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{value}  累计{cumulative}",
            ha="left",
            va="center",
            fontsize=8,
            color=PALETTE["text"],
        )

    return _save_figure(fig, output_dir / PROBLEM2_TRANSFER_TIME_BAR_BASE, formats=(".png", ".svg"))


def _draw_route_arrows(ax, route, positions, color, rad, label):
    for index, (start_node, end_node) in enumerate(zip(route[:-1], route[1:])):
        start = positions[start_node]
        end = positions[end_node]
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.55,
            color=color,
            alpha=0.86,
            shrinkA=14,
            shrinkB=14,
            connectionstyle=f"arc3,rad={rad}",
            zorder=4,
            label=label if index == 0 else None,
        )
        ax.add_patch(arrow)


def draw_route_comparison(problem1_route, problem2_route, problem1_eval, problem2_eval, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    positions = _build_node_positions(problem1_route, problem2_route)
    fig, ax = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    ax.set_aspect("equal")

    _draw_route_arrows(ax, problem1_route, positions, PALETTE["problem1"], -0.08, "问题1：最短转场路径")
    _draw_route_arrows(ax, problem2_route, positions, PALETTE["problem2"], 0.08, "问题2：时间窗惩罚路径")

    for node, (x, y) in positions.items():
        is_depot = node == DEPOT_ID
        ax.scatter(
            [x],
            [y],
            s=520 if is_depot else 340,
            color=PALETTE["problem2"] if is_depot else PALETTE["task"],
            edgecolors=PALETTE["neutral"],
            linewidths=0.9,
            zorder=7,
        )
        ax.text(x, y, "0\n基站" if is_depot else str(node), ha="center", va="center", fontsize=8, color=PALETTE["text"], weight="bold", zorder=9)

    ax.set_title("问题1与问题2巡检路径拓扑对比", loc="left", fontsize=15, weight="bold", color=PALETTE["text"])
    ax.text(
        0.0,
        0.965,
        f"问题1转场时间={problem1_eval['total_travel_time']}；问题2转场时间={problem2_eval['total_travel_time']}，时间窗惩罚={problem2_eval['total_time_window_penalty']}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=PALETTE["muted"],
    )
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.28, 1.28)
    ax.axis("off")
    return _save_figure(fig, output_dir / "problem2_route_comparison", formats=(".png", ".svg"))


def draw_route_comparison(
    problem1_route,
    problem2_route,
    problem1_eval,
    problem2_eval,
    output_dir,
    time_matrix=None,
    output_base_name="problem2_route_comparison",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if time_matrix is None:
        time_matrix = read_time_matrix(EXCEL_PATH)

    graph = build_problem2_topology(time_matrix, node_ids=[DEPOT_ID] + TASK_IDS)
    positions = build_problem2_topology_positions(graph)
    adjacent_edges = [(u, v) for u, v, data in graph.edges(data=True) if data["edge_class"] == "adjacent"]
    bridge_edges = [(u, v) for u, v, data in graph.edges(data=True) if data["edge_class"] == "mst_bridge"]

    fig, ax = plt.subplots(figsize=(8.4, 7.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")

    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=adjacent_edges,
        ax=ax,
        width=0.75,
        edge_color=PALETTE["adjacent_edge"],
        alpha=0.32,
    )
    if bridge_edges:
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=bridge_edges,
            ax=ax,
            width=0.95,
            edge_color=PALETTE["bridge_edge"],
            style="dashed",
            alpha=0.5,
        )

    _draw_route_arrows(ax, problem1_route, positions, PALETTE["problem1"], -0.06, None)
    _draw_route_arrows(ax, problem2_route, positions, PALETTE["problem2"], 0.06, None)

    for node, (x, y) in positions.items():
        is_depot = node == DEPOT_ID
        ax.scatter(
            [x],
            [y],
            s=470 if is_depot else 300,
            color=PALETTE["problem2"] if is_depot else PALETTE["task"],
            edgecolors=PALETTE["neutral"],
            linewidths=0.85,
            zorder=7,
        )
        ax.text(
            x,
            y,
            "0\n基站" if is_depot else str(node),
            ha="center",
            va="center",
            fontsize=7.6,
            color=PALETTE["text"],
            weight="bold",
            zorder=9,
        )

    ax.set_title("前15个任务点旅行时间拓扑与双路径对比", loc="left", fontsize=15, weight="bold", color=PALETTE["text"])
    ax.text(
        0.0,
        0.97,
        f"前15点：最短转场路径转场时间={problem1_eval['total_travel_time']}；时间窗惩罚路径转场时间={problem2_eval['total_travel_time']}，时间窗惩罚={problem2_eval['total_time_window_penalty']}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=PALETTE["muted"],
    )
    ax.text(
        0.0,
        0.925,
        "注：拓扑邻近边为 travel_time<=1 的短转场关系；MST桥接边用于连通15点子图，均为背景参考边。",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color=PALETTE["muted"],
    )
    ax.plot([], [], color=PALETTE["problem1"], lw=1.8, alpha=0.86, label="前15点最短转场路径")
    ax.plot([], [], color=PALETTE["problem2"], lw=1.8, alpha=0.86, label="前15点时间窗惩罚路径")
    ax.plot([], [], color=PALETTE["adjacent_edge"], lw=0.75, alpha=0.45, label="拓扑邻近边")
    if bridge_edges:
        ax.plot([], [], color=PALETTE["bridge_edge"], lw=0.95, ls="--", alpha=0.65, label="MST桥接边")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5, labelspacing=0.85)
    ax.margins(0.12)
    ax.axis("off")
    return _save_figure(fig, output_dir / output_base_name, formats=(".png", ".svg"))


def draw_metric_comparison(comparison_df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = ["总飞行转场时间", "总时间窗惩罚", "综合目标值"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.28, wspace=0.42)
    colors = [PALETTE["problem1"], PALETTE["problem2"]]

    for ax, metric in zip(axes, metrics):
        values = comparison_df[metric].tolist()
        bars = ax.bar(comparison_df["方案"], values, color=colors, edgecolor=PALETTE["neutral"], linewidth=0.6, width=0.58)
        ax.set_title(metric, fontsize=10, weight="bold", color=PALETTE["text"])
        ax.tick_params(axis="x", labelrotation=28, labelsize=7)
        ax.yaxis.grid(True, color=PALETTE["grid"], alpha=0.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(int(value)), ha="center", va="bottom", fontsize=7, color=PALETTE["text"])

    fig.suptitle("飞行转场时间、距离近似值与时间窗目标对比", x=0.06, y=0.96, ha="left", fontsize=14, weight="bold", color=PALETTE["text"])
    fig.text(0.06, 0.89, "飞行距离按题目旅行时间矩阵代价近似表征。", ha="left", va="top", fontsize=8.5, color=PALETTE["muted"])
    return _save_figure(fig, output_dir / "problem2_metric_bar_comparison", formats=(".png", ".svg"))


def draw_gantt(
    schedule_df,
    output_dir,
    output_base_name="problem2_gantt",
    title="前15点时间窗惩罚路径任务执行甘特图",
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_height = max(5.2, 0.34 * len(schedule_df) + 1.8)
    fig, ax = plt.subplots(figsize=(9.2, fig_height))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.82, bottom=0.1)

    y_positions = list(range(len(schedule_df)))
    status_colors = {"窗口内": PALETTE["problem1"], "早到": PALETTE["problem2"], "晚到": PALETTE["neutral"]}
    for y, (_, row) in zip(y_positions, schedule_df.iterrows()):
        window_start = int(row["推荐开始下界"])
        window_end = int(row["推荐开始上界"])
        start_time = int(row["开始执行时间"])
        duration = int(row["巡检驻留时间"])
        ax.broken_barh([(window_start, window_end - window_start)], (y - 0.28, 0.56), facecolors=PALETTE["window"], alpha=0.65, edgecolors="none")
        ax.broken_barh([(start_time, duration)], (y - 0.22, 0.44), facecolors=status_colors[row["状态"]], alpha=0.96, edgecolors=PALETTE["text"], linewidth=0.35)
        ax.text(start_time + max(duration, 1) + 0.25, y, f"{int(row['开始执行时间'])}", ha="left", va="center", fontsize=7, color=PALETTE["text"])

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{int(row['访问序号'])}. 节点{int(row['任务点'])}" for _, row in schedule_df.iterrows()], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("时间", fontsize=10)
    fig.suptitle(title, x=0.13, y=0.96, ha="left", fontsize=15, weight="bold", color=PALETTE["text"])
    fig.text(0.13, 0.91, "浅紫色为推荐时间窗；实色条为即时执行驻留时间。", fontsize=9, color=PALETTE["muted"])
    ax.xaxis.grid(True, color=PALETTE["grid"], alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles = [
        Patch(facecolor=PALETTE["window"], label="推荐时间窗"),
        Patch(facecolor=PALETTE["problem1"], label="窗口内"),
        Patch(facecolor=PALETTE["problem2"], label="早到"),
        Patch(facecolor=PALETTE["neutral"], label="晚到"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    return _save_figure(fig, output_dir / output_base_name, formats=(".png", ".svg"))


def _save_figure(fig, out_base, formats=(".png", ".svg")):
    outputs = []
    for suffix in formats:
        path = Path(out_base).with_suffix(suffix)
        kwargs = {"dpi": 600} if suffix == ".png" else {}
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def _write_minimal_docx(path, paragraphs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = []
    for paragraph in paragraphs:
        style = paragraph.get("style")
        ppr = ""
        if style:
            ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
        body.append(f"<w:p>{ppr}<w:r><w:t>{escape(paragraph['text'])}</w:t></w:r></w:p>")
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body)}<w:sectPr><w:pgSz w:w=\"12240\" w:h=\"15840\"/><w:pgMar w:top=\"1440\" w:right=\"1440\" w:bottom=\"1440\" w:left=\"1440\"/></w:sectPr></w:body>"
        "</w:document>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Arial" w:eastAsia="Microsoft YaHei"/><w:sz w:val="21"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="32"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style>'
        "</w:styles>"
    )
    with ZipFile(path, "w", ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
        docx.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        docx.writestr("word/_rels/document.xml.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        docx.writestr("word/document.xml", document_xml)
        docx.writestr("word/styles.xml", styles_xml)
    return path


def write_solution_docx(path, problem1_eval, problem2_eval, comparison_df):
    paragraphs = [
        {"text": "问题2：考虑时间窗惩罚的单无人机调度综合解答", "style": "Heading1"},
        {"text": "模型目标", "style": "Heading2"},
        {"text": "在即时响应机制下，无人机到达任务点后立即开始巡检，不设置等待变量。第二题目标为总飞行转场时间与时间窗偏差惩罚之和。"},
        {"text": "目标函数：F(route)=总飞行转场时间+Σ[10×max(0,E_i-T_i)^2+20×max(0,T_i-L_i)^2]。其中10为早到惩罚系数，20为晚到惩罚系数。"},
        {"text": "求解方法", "style": "Heading2"},
        {"text": "采用多起点随机扰动生成初始路径，并以综合目标值为评价函数执行2-opt局部搜索。每次路径片段反转后重新计算所有任务开始时间、时间窗惩罚和综合目标值。"},
        {"text": "计算结果", "style": "Heading2"},
        {"text": f"问题1路径综合目标值为{problem1_eval['objective_value']}，其中总飞行转场时间为{problem1_eval['total_travel_time']}，总时间窗惩罚为{problem1_eval['total_time_window_penalty']}。"},
        {"text": f"问题2路径综合目标值为{problem2_eval['objective_value']}，其中总飞行转场时间为{problem2_eval['total_travel_time']}，总时间窗惩罚为{problem2_eval['total_time_window_penalty']}。"},
        {"text": "时效性影响分析", "style": "Heading2"},
        {"text": "引入时间窗惩罚后，路径规划不再只追求空间或转场时间最短，而是在转场效率与任务推荐执行时段之间折中。由于晚到惩罚系数高于早到惩罚系数，算法会优先减少明显延迟任务。"},
        {"text": "配套图件包括双路径拓扑对比图、指标对比图和任务执行甘特图，可用于论文中解释路径变化、目标值构成和各任务实际执行时间。"},
    ]
    return _write_minimal_docx(path, paragraphs)


def run_problem2(excel_path=EXCEL_PATH, output_root=OUTPUT_ROOT, random_starts=RANDOM_STARTS, seed=RANDOM_SEED):
    dirs = _problem2_dirs(output_root)
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    time_matrix = read_time_matrix(excel_path)
    task_attrs = read_task_attributes(excel_path)
    task_attrs_15 = task_attrs.loc[TASK_IDS]

    problem1_route = _load_problem1_route(time_matrix, TASK_IDS, output_root)
    problem1_eval = evaluate_route(problem1_route, time_matrix, task_attrs_15)

    problem2_route, problem2_eval = solve_problem2(time_matrix, task_attrs_15, TASK_IDS, random_starts=random_starts, seed=seed)
    comparison_df = _comparison_dataframe(problem1_eval, problem2_eval)

    route_path = dirs["tables"] / "route.csv"
    schedule_path = dirs["tables"] / "task_schedule.csv"
    comparison_path = dirs["tables"] / "comparison.csv"
    summary_path = dirs["models"] / "summary.json"
    docx_path = dirs["base"] / "problem2_solution.docx"

    problem2_eval["route_detail"].to_csv(route_path, index=False, encoding="utf-8-sig")
    problem2_eval["schedule"].to_csv(schedule_path, index=False, encoding="utf-8-sig")
    comparison_df.to_csv(comparison_path, index=False, encoding="utf-8-sig")

    figure_outputs = []
    figure_outputs.extend(draw_route_comparison(problem1_route, problem2_route, problem1_eval, problem2_eval, dirs["figures"]))
    figure_outputs.extend(draw_problem2_route_network(problem2_eval["route_detail"], problem2_route, dirs["figures"]))
    figure_outputs.extend(draw_problem2_transfer_time_bar(problem2_eval["route_detail"], dirs["figures"]))
    figure_outputs.extend(
        draw_route_comparison(
            problem1_route,
            problem2_route,
            problem1_eval,
            problem2_eval,
            dirs["figures"],
            time_matrix=time_matrix,
            output_base_name="problem2_metric_comparison",
        )
    )
    figure_outputs.extend(draw_metric_comparison(comparison_df, dirs["figures"]))
    figure_outputs.extend(
        draw_gantt(
            problem1_eval["schedule"],
            dirs["figures"],
            output_base_name="problem2_shortest_route_penalty_gantt",
            title="前15点最短转场路径时间惩罚甘特图",
        )
    )
    figure_outputs.extend(draw_gantt(problem2_eval["schedule"], dirs["figures"]))

    write_solution_docx(docx_path, problem1_eval, problem2_eval, comparison_df)

    summary = {
        "任务点": TASK_IDS,
        "惩罚参数": {"早到α": EARLY_PENALTY_WEIGHT, "晚到β": LATE_PENALTY_WEIGHT},
        "算法参数": {"random_starts": int(random_starts), "seed": int(seed), "local_search": "2-opt"},
        "前15点最短转场路径": problem1_route,
        "前15点时间窗惩罚路径": problem2_route,
        "前15点时间窗惩罚路径总飞行转场时间": problem2_eval["total_travel_time"],
        "前15点时间窗惩罚路径总时间窗惩罚": problem2_eval["total_time_window_penalty"],
        "前15点时间窗惩罚路径综合目标值": problem2_eval["objective_value"],
        "说明": "飞行距离按题目旅行时间矩阵代价近似表征。",
    }
    write_json(summary_path, summary)

    return {
        "route": problem2_route,
        "total_travel_time": problem2_eval["total_travel_time"],
        "total_time_window_penalty": problem2_eval["total_time_window_penalty"],
        "objective_value": problem2_eval["objective_value"],
        "route_path": route_path,
        "schedule_path": schedule_path,
        "comparison_path": comparison_path,
        "summary_path": summary_path,
        "docx_path": docx_path,
        "figure_outputs": figure_outputs,
    }


def main():
    result = run_problem2(output_root=OUTPUT_ROOT)
    print("=" * 60)
    print("问题2：考虑时间窗惩罚的单无人机调度")
    print("=" * 60)
    print("最优路径：")
    print(" -> ".join(map(str, result["route"])))
    print("总飞行转场时间：", result["total_travel_time"])
    print("总时间窗惩罚：", result["total_time_window_penalty"])
    print("综合目标值：", result["objective_value"])
    print("结果目录：", Path(result["summary_path"]).parent.parent)


if __name__ == "__main__":
    main()
