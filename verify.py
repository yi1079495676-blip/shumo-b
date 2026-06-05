# -*- coding: utf-8 -*-
"""
verify_algorithms.py

作用：
    从 main.py 生成的 json 文件中读取随机种子和随机15个任务点，
    然后使用其他算法验证第一题TSP结果。

运行方式：
    python verify_algorithms.py
"""

import os
import json
import random
import math
import pandas as pd


# =========================
# 1. 文件路径设置
# =========================

EXCEL_PATH = "data_raw/附录1 参考算例(2).xlsx"

SUMMARY_PATH = "output_models/problem1_random15_summary.json"

DEPOT_ID = 0


# =========================
# 2. 读取 main.py 保存的随机结果
# =========================

def read_main_summary(summary_path):
    """
    读取 main.py 保存的随机种子和随机15个任务点
    """

    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            f"没有找到 {summary_path}，请先运行 main.py"
        )

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    random_seed = summary["随机种子"]
    selected_tasks = summary["随机抽取任务点"]

    print("成功读取 main.py 的随机结果")
    print("随机种子：", random_seed)
    print("随机抽取任务点：", selected_tasks)

    return random_seed, selected_tasks


# =========================
# 3. 读取旅行时间矩阵
# =========================

def read_time_matrix(excel_path):
    """
    读取 Excel 中的旅行时间矩阵
    """

    raw_matrix = pd.read_excel(
        excel_path,
        sheet_name="旅行时间矩阵",
        header=None
    )

    col_ids = raw_matrix.iloc[0, 1:].astype(int).tolist()
    row_ids = raw_matrix.iloc[1:, 0].astype(int).tolist()
    matrix_values = raw_matrix.iloc[1:, 1:].values

    time_matrix = pd.DataFrame(
        matrix_values,
        index=row_ids,
        columns=col_ids
    ).astype(int)

    return time_matrix


# =========================
# 4. 计算路径总时间
# =========================

def calc_route_cost(time_matrix, route):
    """
    计算一条路径的总飞行转场时间
    """

    total = 0

    for start_node, end_node in zip(route[:-1], route[1:]):
        total += int(time_matrix.loc[start_node, end_node])

    return total


# =========================
# 5. 算法一：最近邻算法
# =========================

def nearest_neighbor(time_matrix, depot_id, tasks):
    """
    最近邻算法：
        每一步都选择离当前节点最近的未访问任务点
    """

    unvisited = set(tasks)
    route = [depot_id]
    current_node = depot_id

    while unvisited:
        next_node = min(
            unvisited,
            key=lambda node: int(time_matrix.loc[current_node, node])
        )

        route.append(next_node)
        unvisited.remove(next_node)
        current_node = next_node

    route.append(depot_id)

    cost = calc_route_cost(time_matrix, route)

    return route, cost


# =========================
# 6. 算法二：2-opt局部优化
# =========================

def two_opt(time_matrix, route):
    """
    2-opt算法：
        尝试反转路径中的一段，如果总时间变短，就接受
    """

    best_route = route[:]
    best_cost = calc_route_cost(time_matrix, best_route)

    improved = True

    while improved:
        improved = False

        for i in range(1, len(best_route) - 2):
            for k in range(i + 1, len(best_route) - 1):

                new_route = (
                    best_route[:i]
                    + best_route[i:k + 1][::-1]
                    + best_route[k + 1:]
                )

                new_cost = calc_route_cost(time_matrix, new_route)

                if new_cost < best_cost:
                    best_route = new_route
                    best_cost = new_cost
                    improved = True
                    break

            if improved:
                break

    return best_route, best_cost


# =========================
# 7. 算法三：模拟退火
# =========================

def simulated_annealing(
    time_matrix,
    depot_id,
    tasks,
    seed,
    max_iter=20000,
    init_temp=10.0,
    cooling_rate=0.9995
):
    """
    模拟退火算法：
        允许偶尔接受更差路径，用来跳出局部最优
    """

    random.seed(seed)

    current_tasks = tasks[:]
    random.shuffle(current_tasks)

    current_route = [depot_id] + current_tasks + [depot_id]
    current_cost = calc_route_cost(time_matrix, current_route)

    best_route = current_route[:]
    best_cost = current_cost

    temperature = init_temp

    for _ in range(max_iter):

        i, k = sorted(
            random.sample(
                range(1, len(current_route) - 1),
                2
            )
        )

        new_route = (
            current_route[:i]
            + current_route[i:k + 1][::-1]
            + current_route[k + 1:]
        )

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


# =========================
# 8. 打印结果
# =========================

def print_result(name, route, cost):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    print("巡检顺序：")
    print(" -> ".join(map(str, route)))
    print("总飞行转场时间：", cost)


# =========================
# 9. 主程序
# =========================

def main():

    print("=" * 60)
    print("读取 main.py 随机种子与任务点，并使用其他算法验证")
    print("=" * 60)

    # 读取 main.py 的随机结果
    random_seed, selected_tasks = read_main_summary(SUMMARY_PATH)

    # 读取旅行时间矩阵
    time_matrix = read_time_matrix(EXCEL_PATH)

    # 最近邻算法
    nn_route, nn_cost = nearest_neighbor(
        time_matrix=time_matrix,
        depot_id=DEPOT_ID,
        tasks=selected_tasks
    )

    # 最近邻 + 2-opt
    two_opt_route, two_opt_cost = two_opt(
        time_matrix=time_matrix,
        route=nn_route
    )

    # 模拟退火
    sa_route, sa_cost = simulated_annealing(
        time_matrix=time_matrix,
        depot_id=DEPOT_ID,
        tasks=selected_tasks,
        seed=random_seed
    )

    # 输出结果
    print_result("最近邻算法", nn_route, nn_cost)
    print_result("最近邻 + 2-opt算法", two_opt_route, two_opt_cost)
    print_result("模拟退火算法", sa_route, sa_cost)


if __name__ == "__main__":
    main()