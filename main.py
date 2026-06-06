# -*- coding: utf-8 -*-
import sys

from src.problem1.solve import main as run_problem1_main
from src.problem2.solve import main as run_problem2_main


DEFAULT_TARGET = "problem1"

RUNNERS = {
    "problem1": run_problem1_main,
    "problem2": run_problem2_main,
}


def run_target(target=DEFAULT_TARGET):
    if target == "all":
        for runner in RUNNERS.values():
            runner()
        return

    if target not in RUNNERS:
        available = ", ".join([*RUNNERS.keys(), "all"])
        raise SystemExit(f"未知问题：{target}。可选项：{available}")

    RUNNERS[target]()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    target = argv[0] if argv else DEFAULT_TARGET
    run_target(target)


if __name__ == "__main__":
    main()
