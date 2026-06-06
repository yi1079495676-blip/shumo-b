# -*- coding: utf-8 -*-
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT / "data_raw"
EXCEL_PATH = DATA_RAW_DIR / "附录1 参考算例(2).xlsx"

OUTPUT_ROOT = ROOT / "outputs"
PROBLEM1_OUTPUT_DIR = OUTPUT_ROOT / "problem1"
PROBLEM2_OUTPUT_DIR = OUTPUT_ROOT / "problem2"
TOPOLOGY_OUTPUT_DIR = OUTPUT_ROOT / "topology"

LEGACY_TABLE_DIR = ROOT / "output_tables"
LEGACY_MODEL_DIR = ROOT / "output_models"
LEGACY_FIGURE_DIR = ROOT / "output_figures"
