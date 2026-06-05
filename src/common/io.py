# -*- coding: utf-8 -*-
import json
from pathlib import Path

import pandas as pd


def read_time_matrix(excel_path):
    raw_matrix = pd.read_excel(excel_path, sheet_name="旅行时间矩阵", header=None)

    col_ids = raw_matrix.iloc[0, 1:].astype(int).tolist()
    row_ids = raw_matrix.iloc[1:, 0].astype(int).tolist()
    matrix_values = raw_matrix.iloc[1:, 1:].values

    return pd.DataFrame(matrix_values, index=row_ids, columns=col_ids).astype(int)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
