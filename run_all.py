# -*- coding: utf-8 -*-
"""MOT LENH CHAY TAT CA:   python run_all.py
Tuy chon: --quick (chay thu), --only 1 2 (chi chay mot so buoc), --seeds 5"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = {1: "s1_paper.py", 2: "s2_data_figures.py", 3: "s3_experiments.py", 4: "s4_federated.py", 5: "s5_final.py", 6: "s6_compare.py", 7: "s7_nang_cap.py"}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", type=int, default=list(STEPS))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    extra = ["--seeds", str(a.seeds)]
    if a.quick:
        extra += ["--quick", "--out", str(root / "outputs_quick")]
    (root / "logs").mkdir(exist_ok=True)
    for i in a.only:
        t = time.time()
        print(f"\n========== BUOC {i}: {STEPS[i]} ==========", flush=True)
        with open(root / "logs" / f"buoc{i}.log", "w", encoding="utf-8") as f:
            pr = subprocess.Popen([sys.executable, "-u", str(root / "src" / STEPS[i])] + extra, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                  env={**__import__("os").environ, "PYTHONUTF8": "1"})
            for line in pr.stdout:
                print(line, end="", flush=True)
                f.write(line)
        if pr.wait():
            sys.exit(f"Buoc {i} loi - xem logs/buoc{i}.log")
        print(f"---------- buoc {i} xong sau {(time.time() - t) / 60:.1f} phut", flush=True)
