# -*- coding: utf-8 -*-
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.io import read_time_matrix, write_json
from src.common.paths import (
    EXCEL_PATH,
    LEGACY_MODEL_DIR,
    LEGACY_TABLE_DIR,
    OUTPUT_ROOT,
)
from src.common.tsp import build_route_detail, solve_tsp_dynamic_programming


DEPOT_ID = 0
TASK_IDS = list(range(1, 16))


def select_fixed_tasks(task_ids=TASK_IDS):
    return list(task_ids)


def _problem1_dirs(output_root):
    base_dir = output_root / "problem1"
    return {
        "tables": base_dir / "tables",
        "models": base_dir / "models",
        "figures": base_dir / "figures",
    }


def _write_problem1_outputs(time_matrix, selected_tasks, best_route, best_cost, output_root, write_legacy):
    dirs = _problem1_dirs(output_root)
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    selected_nodes = [DEPOT_ID] + selected_tasks
    sub_time_matrix = time_matrix.loc[selected_nodes, selected_nodes]
    route_df = build_route_detail(time_matrix, best_route)

    sub_matrix_path = dirs["tables"] / "time_matrix.csv"
    route_path = dirs["tables"] / "route.csv"
    summary_table_path = dirs["tables"] / "summary.csv"
    summary_json_path = dirs["models"] / "summary.json"

    sub_time_matrix.to_csv(sub_matrix_path, encoding="utf-8-sig")
    route_df.to_csv(route_path, index=False, encoding="utf-8-sig")

    summary = {
        "基站ID": DEPOT_ID,
        "任务点选择方式": "固定前15个任务点",
        "选定任务点": selected_tasks,
        "最优巡检顺序": best_route,
        "最小总飞行转场时间": int(best_cost),
    }
    write_json(summary_json_path, summary)

    summary_df = pd.DataFrame(
        [
            {
                "最优巡检顺序": " -> ".join(map(str, best_route)),
                "最小总飞行转场时间": int(best_cost),
            }
        ]
    )
    summary_df.to_csv(summary_table_path, index=False, encoding="utf-8-sig")

    if write_legacy:
        LEGACY_TABLE_DIR.mkdir(parents=True, exist_ok=True)
        LEGACY_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        sub_time_matrix.to_csv(LEGACY_TABLE_DIR / "problem1_first15_time_matrix.csv", encoding="utf-8-sig")
        route_df.to_csv(LEGACY_TABLE_DIR / "problem1_first15_route.csv", index=False, encoding="utf-8-sig")
        route_df.to_csv(LEGACY_TABLE_DIR / "problem1_route.csv", index=False, encoding="utf-8-sig")
        summary_df.to_csv(LEGACY_TABLE_DIR / "problem1_summary.csv", index=False, encoding="utf-8-sig")
        write_json(LEGACY_MODEL_DIR / "problem1_first15_summary.json", summary)

    return {
        "selected_tasks": selected_tasks,
        "best_route": best_route,
        "best_cost": int(best_cost),
        "route_path": route_path,
        "time_matrix_path": sub_matrix_path,
        "summary_path": summary_json_path,
    }


def run_problem1(excel_path=EXCEL_PATH, output_root=OUTPUT_ROOT, write_legacy=False):
    time_matrix = read_time_matrix(excel_path)
    selected_tasks = select_fixed_tasks()
    best_route, best_cost = solve_tsp_dynamic_programming(
        time_matrix=time_matrix,
        depot_id=DEPOT_ID,
        task_ids=selected_tasks,
    )
    return _write_problem1_outputs(
        time_matrix=time_matrix,
        selected_tasks=selected_tasks,
        best_route=best_route,
        best_cost=best_cost,
        output_root=output_root,
        write_legacy=write_legacy,
    )


def main():
    result = run_problem1(write_legacy=True)
    print("=" * 60)
    print("问题1：固定前15个任务点并求解单无人机TSP")
    print("=" * 60)
    print("固定选取的前15个任务点为：")
    print(result["selected_tasks"])
    print("\n最优巡检顺序：")
    print(" -> ".join(map(str, result["best_route"])))
    print("\n最小总飞行转场时间：")
    print(result["best_cost"])
    print("\n结果已保存到：")
    print(result["summary_path"])


if __name__ == "__main__":
    main()
