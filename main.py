# -*- coding: utf-8 -*-
"""
问题1：固定前15个任务点，求解单无人机TSP问题

目标：
    在不考虑时间窗、不考虑资源预算的情况下，
    选取编号1~15的前15个任务点，
    无人机从基站0出发，访问全部选定任务点后返回基站0，
    使总飞行转场时间最小。

运行方式：
    在 VS Code 终端输入：
    python main.py
"""

import os
import math
import json
import pandas as pd


# =========================
# 1. 基础路径设置
# =========================

# Excel 文件路径
EXCEL_PATH = "data_raw/附录1 参考算例(2).xlsx"

# 输出文件夹
OUTPUT_TABLE_DIR = "output_tables"
OUTPUT_MODEL_DIR = "output_models"

# 自动创建输出文件夹
os.makedirs(OUTPUT_TABLE_DIR, exist_ok=True)
os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)


# =========================
# 2. 参数设置
# =========================

# 基站编号
DEPOT_ID = 0

# 固定选取前15个任务点：1~15
TASK_IDS = list(range(1, 16))


# =========================
# 3. 读取旅行时间矩阵
# =========================

def read_time_matrix(excel_path):
    """
    读取附件中的旅行时间矩阵。

    输入：
        excel_path: Excel 文件路径

    输出：
        time_matrix: DataFrame格式的旅行时间矩阵
                     行索引和列索引都是节点ID，范围为0~50
    """

    try:
        # header=None 表示不把第一行自动当成表头
        raw_matrix = pd.read_excel(
            excel_path,
            sheet_name="旅行时间矩阵",
            header=None
        )

        # 第一行第2列开始是列节点ID
        col_ids = raw_matrix.iloc[0, 1:].astype(int).tolist()

        # 第一列第2行开始是行节点ID
        row_ids = raw_matrix.iloc[1:, 0].astype(int).tolist()

        # 真正的矩阵数据在第2行第2列开始
        matrix_values = raw_matrix.iloc[1:, 1:].values

        # 构造 DataFrame
        time_matrix = pd.DataFrame(
            matrix_values,
            index=row_ids,
            columns=col_ids
        ).astype(int)

        print("旅行时间矩阵读取成功")
        print("矩阵维度：", time_matrix.shape)
        print("节点编号范围：", min(row_ids), "到", max(row_ids))

        return time_matrix

    except FileNotFoundError:
        print("错误：没有找到 Excel 文件。")
        print("请检查文件是否放在：", excel_path)
        raise

    except Exception as e:
        print("读取旅行时间矩阵时出错：", e)
        raise


# =========================
# 4. 固定选取前15个任务点
# =========================

def select_fixed_tasks(task_ids=TASK_IDS):
    """
    固定选取前15个任务点。

    输入：
        task_ids: 固定任务点ID列表，默认为1~15

    输出：
        selected_tasks: 选定任务点ID列表
    """

    selected_tasks = list(task_ids)

    print("\n固定选取的前15个任务点为：")
    print(selected_tasks)

    return selected_tasks


# =========================
# 5. Held-Karp 动态规划求解TSP
# =========================

def solve_tsp_dynamic_programming(time_matrix, depot_id, task_ids):
    """
    使用 Held-Karp 动态规划算法精确求解 TSP。

    输入：
        time_matrix: 旅行时间矩阵
        depot_id: 基站ID
        task_ids: 需要访问的任务点ID列表

    输出：
        best_route: 最优路径，例如 [0, 4, 39, ..., 0]
        best_cost: 最小总飞行转场时间
    """

    n = len(task_ids)

    # dp[(mask, j)] = (最小成本, 前一个任务点下标)
    # mask 表示已经访问过哪些任务点
    # j 表示当前停在 task_ids[j]
    dp = {}

    # 初始化：从基站直接飞到每个任务点
    for j, node_j in enumerate(task_ids):
        mask = 1 << j
        cost = int(time_matrix.loc[depot_id, node_j])
        dp[(mask, j)] = (cost, -1)

    # 状态转移
    for mask in range(1 << n):
        for j in range(n):
            if not (mask & (1 << j)):
                continue

            if (mask, j) not in dp:
                continue

            current_cost, _ = dp[(mask, j)]
            current_node = task_ids[j]

            # 尝试从当前节点飞到下一个未访问任务点
            for k in range(n):
                if mask & (1 << k):
                    continue

                next_node = task_ids[k]
                next_mask = mask | (1 << k)

                new_cost = current_cost + int(time_matrix.loc[current_node, next_node])

                if (next_mask, k) not in dp or new_cost < dp[(next_mask, k)][0]:
                    dp[(next_mask, k)] = (new_cost, j)

    # 所有任务点都访问后的状态
    full_mask = (1 << n) - 1

    # 找最后一个任务点，并加上返回基站的时间
    best_cost = math.inf
    best_end = None

    for j, node_j in enumerate(task_ids):
        route_cost, _ = dp[(full_mask, j)]
        total_cost = route_cost + int(time_matrix.loc[node_j, depot_id])

        if total_cost < best_cost:
            best_cost = total_cost
            best_end = j

    # 反向回溯路径
    route_task_indices = []
    mask = full_mask
    current = best_end

    while current != -1:
        route_task_indices.append(current)
        _, previous = dp[(mask, current)]
        mask = mask ^ (1 << current)
        current = previous

    # 反转得到正向路径
    route_task_indices.reverse()

    # 转换为真实节点ID，并加上基站起点和终点
    best_route = [depot_id] + [task_ids[i] for i in route_task_indices] + [depot_id]

    return best_route, best_cost


# =========================
# 6. 生成路径明细表
# =========================

def build_route_detail(time_matrix, route):
    """
    根据路径生成每一段的飞行时间明细表。

    输入：
        time_matrix: 旅行时间矩阵
        route: 最优路径

    输出：
        route_df: 路径明细DataFrame
    """

    records = []
    total_time = 0

    for step, (from_node, to_node) in enumerate(zip(route[:-1], route[1:]), start=1):
        travel_time = int(time_matrix.loc[from_node, to_node])
        total_time += travel_time

        records.append({
            "序号": step,
            "起点": from_node,
            "终点": to_node,
            "本段飞行转场时间": travel_time,
            "累计飞行转场时间": total_time
        })

    route_df = pd.DataFrame(records)

    return route_df
# =========================
# 生成问题1正式路径明细表
# =========================

def save_problem1_route_table(time_matrix, best_route, best_cost):
    """
    保存问题1的最优路径明细表。

    输入：
        time_matrix: 旅行时间矩阵
        best_route: 最优路径，例如 [0, 13, 2, ..., 0]
        best_cost: 最小总飞行转场时间

    输出：
        output_tables/problem1_route.csv
        output_tables/problem1_summary.csv
    """

    import os
    import pandas as pd

    os.makedirs("output_tables", exist_ok=True)

    records = []
    cumulative_time = 0

    for step, (start_node, end_node) in enumerate(zip(best_route[:-1], best_route[1:]), start=1):
        travel_time = int(time_matrix.loc[start_node, end_node])
        cumulative_time += travel_time

        records.append({
            "序号": step,
            "起点": start_node,
            "终点": end_node,
            "本段飞行转场时间": travel_time,
            "累计飞行转场时间": cumulative_time
        })

    route_df = pd.DataFrame(records)

    route_path = "output_tables/problem1_route.csv"
    route_df.to_csv(route_path, index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame([{
        "最优巡检顺序": " -> ".join(map(str, best_route)),
        "最小总飞行转场时间": best_cost
    }])

    summary_path = "output_tables/problem1_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n问题1路径明细表已保存：")
    print(route_path)

    print("\n问题1汇总结果已保存：")
    print(summary_path)

    print("\n问题1路径明细表：")
    print(route_df)

    print("\n问题1汇总结果：")
    print(summary_df)

# =========================
# 7. 主程序
# =========================

def main():
    print("=" * 60)
    print("问题1：固定前15个任务点并求解单无人机TSP")
    print("=" * 60)

    # 读取旅行时间矩阵
    time_matrix = read_time_matrix(EXCEL_PATH)

    # 固定选取前15个任务点
    selected_tasks = select_fixed_tasks()

    # 构造当前问题的节点集合
    selected_nodes = [DEPOT_ID] + selected_tasks

    # 截取子矩阵
    sub_time_matrix = time_matrix.loc[selected_nodes, selected_nodes]

    # 保存子矩阵
    sub_matrix_path = os.path.join(
        OUTPUT_TABLE_DIR,
        "problem1_first15_time_matrix.csv"
    )
    sub_time_matrix.to_csv(sub_matrix_path, encoding="utf-8-sig")

    print("\n问题1使用的节点集合：")
    print(selected_nodes)

    print("\n16×16旅行时间子矩阵已保存到：")
    print(sub_matrix_path)

    # 求解TSP
    best_route, best_cost = solve_tsp_dynamic_programming(
        time_matrix=time_matrix,
        depot_id=DEPOT_ID,
        task_ids=selected_tasks
    )

    # 输出结果
    print("\n最优巡检顺序：")
    print(" -> ".join(map(str, best_route)))

    print("\n最小总飞行转场时间：")
    print(best_cost)
    save_problem1_route_table(time_matrix, best_route, best_cost)

    # 生成路径明细表
    route_df = build_route_detail(time_matrix, best_route)

    # 保存路径明细
    route_path = os.path.join(
        OUTPUT_TABLE_DIR,
        "problem1_first15_route.csv"
    )
    route_df.to_csv(route_path, index=False, encoding="utf-8-sig")

    # 保存汇总结果
    summary = {
        "基站ID": DEPOT_ID,
        "任务点选择方式": "固定前15个任务点",
        "选定任务点": selected_tasks,
        "最优巡检顺序": best_route,
        "最小总飞行转场时间": int(best_cost)
    }

    summary_path = os.path.join(
        OUTPUT_MODEL_DIR,
        "problem1_first15_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)

    print("\n路径明细已保存到：")
    print(route_path)

    print("\n汇总结果已保存到：")
    print(summary_path)

    print("\n路径明细表：")
    print(route_df)


if __name__ == "__main__":
    main()
