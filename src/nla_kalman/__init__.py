"""Research runner for a checked-out copy of the NLA-Kalman project."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    stages = (
        "equivalence",
        "stress",
        "initial_conditions",
        "cases",
        "dimension",
        "cost",
        "plots",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("all", *stages), default="all")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if not (root / "experiments/equivalence.py").is_file():
        root = Path.cwd()
    if not (root / "experiments/equivalence.py").is_file():
        parser.error("Run from the NLA-Kalman project checkout")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    for stage in stages if args.stage == "all" else (args.stage,):
        print(f"Running {stage}", flush=True)
        subprocess.run(
            [sys.executable, root / "experiments" / (stage + ".py")],
            cwd=root,
            env=env,
            check=True,
        )
