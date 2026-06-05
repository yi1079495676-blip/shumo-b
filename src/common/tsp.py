# -*- coding: utf-8 -*-
import math

import pandas as pd


def solve_tsp_dynamic_programming(time_matrix, depot_id, task_ids):
    n = len(task_ids)
    dp = {}

    for j, node_j in enumerate(task_ids):
        mask = 1 << j
        cost = int(time_matrix.loc[depot_id, node_j])
        dp[(mask, j)] = (cost, -1)

    for mask in range(1 << n):
        for j in range(n):
            if not (mask & (1 << j)):
                continue
            if (mask, j) not in dp:
                continue

            current_cost, _ = dp[(mask, j)]
            current_node = task_ids[j]

            for k in range(n):
                if mask & (1 << k):
                    continue

                next_node = task_ids[k]
                next_mask = mask | (1 << k)
                new_cost = current_cost + int(time_matrix.loc[current_node, next_node])

                if (next_mask, k) not in dp or new_cost < dp[(next_mask, k)][0]:
                    dp[(next_mask, k)] = (new_cost, j)

    full_mask = (1 << n) - 1
    best_cost = math.inf
    best_end = None

    for j, node_j in enumerate(task_ids):
        route_cost, _ = dp[(full_mask, j)]
        total_cost = route_cost + int(time_matrix.loc[node_j, depot_id])

        if total_cost < best_cost:
            best_cost = total_cost
            best_end = j

    route_task_indices = []
    mask = full_mask
    current = best_end

    while current != -1:
        route_task_indices.append(current)
        _, previous = dp[(mask, current)]
        mask = mask ^ (1 << current)
        current = previous

    route_task_indices.reverse()
    best_route = [depot_id] + [task_ids[i] for i in route_task_indices] + [depot_id]
    return best_route, best_cost


def build_route_detail(time_matrix, route):
    records = []
    total_time = 0

    for step, (from_node, to_node) in enumerate(zip(route[:-1], route[1:]), start=1):
        travel_time = int(time_matrix.loc[from_node, to_node])
        total_time += travel_time
        records.append(
            {
                "序号": step,
                "起点": from_node,
                "终点": to_node,
                "本段飞行转场时间": travel_time,
                "累计飞行转场时间": total_time,
            }
        )

    return pd.DataFrame(records)


def calc_route_cost(time_matrix, route):
    return sum(int(time_matrix.loc[start, end]) for start, end in zip(route[:-1], route[1:]))
