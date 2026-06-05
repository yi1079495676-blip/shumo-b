# -*- coding: utf-8 -*-
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.io import read_time_matrix
from src.common.paths import EXCEL_PATH, PROBLEM1_OUTPUT_DIR
from src.common.tsp import calc_route_cost


SUMMARY_PATH = PROBLEM1_OUTPUT_DIR / "models" / "summary.json"
DEPOT_ID = 0
SA_SEED = 2026


def read_main_summary(summary_path=SUMMARY_PATH):
    if not summary_path.exists():
        raise FileNotFoundError(f"没有找到 {summary_path}，请先运行 main.py")

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    selected_tasks = summary["选定任务点"]
    print("成功读取 main.py 的固定前15个任务点结果")
    print("选定任务点：", selected_tasks)
    return selected_tasks


def nearest_neighbor(time_matrix, depot_id, tasks):
    unvisited = set(tasks)
    route = [depot_id]
    current_node = depot_id

    while unvisited:
        next_node = min(unvisited, key=lambda node: int(time_matrix.loc[current_node, node]))
        route.append(next_node)
        unvisited.remove(next_node)
        current_node = next_node

    route.append(depot_id)
    return route, calc_route_cost(time_matrix, route)


def two_opt(time_matrix, route):
    best_route = route[:]
    best_cost = calc_route_cost(time_matrix, best_route)
    improved = True

    while improved:
        improved = False
        for i in range(1, len(best_route) - 2):
            for k in range(i + 1, len(best_route) - 1):
                new_route = best_route[:i] + best_route[i : k + 1][::-1] + best_route[k + 1 :]
                new_cost = calc_route_cost(time_matrix, new_route)

                if new_cost < best_cost:
                    best_route = new_route
                    best_cost = new_cost
                    improved = True
                    break

            if improved:
                break

    return best_route, best_cost


def simulated_annealing(
    time_matrix,
    depot_id,
    tasks,
    seed=SA_SEED,
    max_iter=20000,
    init_temp=10.0,
    cooling_rate=0.9995,
):
    random.seed(seed)
    current_tasks = tasks[:]
    random.shuffle(current_tasks)

    current_route = [depot_id] + current_tasks + [depot_id]
    current_cost = calc_route_cost(time_matrix, current_route)
    best_route = current_route[:]
    best_cost = current_cost
    temperature = init_temp

    for _ in range(max_iter):
        i, k = sorted(random.sample(range(1, len(current_route) - 1), 2))
        new_route = current_route[:i] + current_route[i : k + 1][::-1] + current_route[k + 1 :]
        new_cost = calc_route_cost(time_matrix, new_route)
        diff = new_cost - current_cost

        if diff < 0 or random.random() < math.exp(-diff / temperature):
            current_route = new_route
            current_cost = new_cost

            if current_cost < best_cost:
                best_route = current_route[:]
                best_cost = current_cost

        temperature *= cooling_rate
        if temperature < 1e-8:
            break

    return best_route, best_cost


def print_result(name, route, cost):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print("巡检顺序：")
    print(" -> ".join(map(str, route)))
    print("总飞行转场时间：", cost)


def main():
    print("=" * 60)
    print("读取 main.py 固定前15个任务点，并使用其他算法验证")
    print("=" * 60)

    selected_tasks = read_main_summary()
    time_matrix = read_time_matrix(EXCEL_PATH)

    nn_route, nn_cost = nearest_neighbor(time_matrix, DEPOT_ID, selected_tasks)
    two_opt_route, two_opt_cost = two_opt(time_matrix, nn_route)
    sa_route, sa_cost = simulated_annealing(time_matrix, DEPOT_ID, selected_tasks)

    print_result("最近邻算法", nn_route, nn_cost)
    print_result("最近邻 + 2-opt算法", two_opt_route, two_opt_cost)
    print_result("模拟退火算法", sa_route, sa_cost)


if __name__ == "__main__":
    main()
