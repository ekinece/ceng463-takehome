"""Reproduce every result in the report, in protocol order.

    python run_all.py

Order matters: Q1 creates the frozen splits; Q2/Q4 save tuned models; Q5
freezes the selection rule and is the only step that loads the test split.
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["fetch_data.py", "q1_data_prep.py", "q2_classification.py", "q3_regression.py",
         "q4_trees.py", "check_dt_ties.py", "q5_selection.py"]

if __name__ == "__main__":
    import json
    times = {}
    for s in STEPS:
        t0 = time.time()
        print(f"=== {s} ===", flush=True)
        subprocess.run([sys.executable, "-W", "ignore", s], cwd=SRC, check=True)
        times[s] = round(time.time() - t0, 1)
        print(f"=== {s} done in {times[s]:.0f}s ===", flush=True)
    subprocess.run([sys.executable, "make_report_tables.py"], cwd=SRC, check=True)
    (SRC.parent / "results" / "runtime_seconds.json").write_text(json.dumps(times, indent=2))
