# -*- coding: utf-8 -*-
"""Demo: du doan mot file CSV bang mo hinh de xuat.
   python src/predict.py                      (data mau)
   python src/predict.py --input my_flows.csv (data cua minh)
Chi doc file CSV offline. Chi nap file .joblib do chinh ban huan luyen."""
import argparse
import sys

import numpy as np
import pandas as pd

from common import CAT_COLS, ROOT
from proposed import logp, softmax


def predict(b, d: pd.DataFrame):
    need = [c for c in b["prep"].pre.num if not c.startswith("f_")] + CAT_COLS
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise ValueError(f"File thieu cot: {miss[:8]}")
    d = d.copy()
    for c in CAT_COLS:
        d[c] = d[c].astype(str).str.strip().str.lower()
    for c in need:
        if c not in CAT_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    X = b["prep"].transform(d)
    P = sum(w * m.predict_proba(X) for w, m in zip(b["weights"], b["models"]))
    return softmax(logp(softmax(logp(P) + b["bias"])) / b["T"])


def main():
    import joblib
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "outputs" / "F_cuoi_ky" / "model_de_xuat.joblib"))
    p.add_argument("--input", default=str(ROOT / "outputs" / "F_cuoi_ky" / "sample_flows.csv"))
    p.add_argument("--n", type=int, default=20)
    a = p.parse_args()
    try:
        b, d = joblib.load(a.model), pd.read_csv(a.input, encoding="utf-8-sig")
        P = predict(b, d)
    except (OSError, ValueError) as e:
        sys.exit(f"LOI: {e}")
    cls = np.array(b["classes"])
    r = pd.DataFrame({"du_doan": cls[P.argmax(1)], "tin_cay": P.max(1).round(3)})
    if "attack_cat" in d:
        r.insert(0, "thuc_te", d.attack_cat.values)
        print(f"Accuracy tren file: {100 * (r.thuc_te == r.du_doan).mean():.2f}% ({len(r)} dong)")
    print(r.head(a.n).to_string())
    r.to_csv(str(a.input).rsplit(".", 1)[0] + "_ket_qua.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
