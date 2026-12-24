# -*- coding: utf-8 -*-
"""Phan dung chung: du lieu, tien xu ly chong ro ri, metric, kieu hinh, luu bang."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CAT_COLS = ["proto", "service", "state"]
CLASSES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
           "Analysis", "Backdoor", "Shellcode", "Worms"]
# thu tu truc x trong Figure 5/7/9 cua bai bao
PAPER_ORDER = ["Normal", "Reconnaissance", "Backdoor", "DoS", "Exploits", "Analysis",
               "Fuzzers", "Worms", "Shellcode", "Generic"]
FILES = {"train": "UNSW_NB15_training-set.csv", "test": "UNSW_NB15_testing-set.csv"}


def get_args(desc: str):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--pdf", default=str(ROOT / "data" / "tyaf041.pdf"))
    p.add_argument("--out", default=str(ROOT / "outputs"))
    p.add_argument("--quick", action="store_true", help="chay thu nhanh (KHONG bao cao so nay)")
    p.add_argument("--seeds", type=int, default=5, help="so seed cho thi nghiem cuoi ky")
    a = p.parse_args()
    a.data_dir, a.out, a.pdf = Path(a.data_dir), Path(a.out), Path(a.pdf)
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def log(*x):
    print(time.strftime("[%H:%M:%S]"), *x, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ du lieu
def load(args):
    out = {}
    for k, name in FILES.items():
        p = args.data_dir / name
        if not p.exists():
            sys.exit(f"Thieu file {p}\n-> chep 2 file CSV cua UNSW-NB15 vao thu muc data\\ (xem README).")
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        d.columns = [c.strip().lower() for c in d.columns]
        d["attack_cat"] = d["attack_cat"].fillna("Normal").str.strip().replace({"Backdoors": "Backdoor"})
        for c in CAT_COLS:
            d[c] = d[c].astype(str).str.strip().str.lower()
        out[k] = d
    n = (len(out["train"]), len(out["test"]))
    if n != (175341, 82332):
        if n == (82332, 175341):
            log("Ten file bi hoan doi (ban mirror) -> tu dong doi lai.")
            out = {"train": out["test"], "test": out["train"]}
        else:
            log(f"CANH BAO: so dong {n} khac ban chinh thuc (175341, 82332).")
    return out["train"], out["test"]


def features(d: pd.DataFrame, keep_id: bool = False) -> list:
    drop = {"attack_cat", "label"} | (set() if keep_id else {"id"})
    return [c for c in d.columns if c not in drop]


def row_hash(d, cols):
    return pd.util.hash_pandas_object(d[cols], index=False).to_numpy()


def dedup(d: pd.DataFrame):
    """Bo ban ghi trung (cung 42 dac trung); nhom trung nhung KHAC nhan -> bo ca nhom."""
    f = features(d)
    h = row_hash(d, f)
    n = pd.DataFrame({"h": h, "y": d["attack_cat"].to_numpy()}).groupby("h")["y"].transform("nunique").to_numpy()
    conflict = n > 1
    dup = pd.Series(h).duplicated().to_numpy() & ~conflict
    keep = ~(conflict | dup)
    return d[keep].reset_index(drop=True), {"rows": len(d), "duplicates": int(dup.sum()),
                                           "label_conflicts": int(conflict.sum()), "kept": int(keep.sum())}


def clean_official(train, test):
    """Official split da lam sach: dedup trong tung tap + bo dong test trung train."""
    tr, a = dedup(train)
    te, b = dedup(test)
    f = features(train)
    cross = np.isin(row_hash(te, f), row_hash(tr, f))
    te = te[~cross].reset_index(drop=True)
    return tr, te, {"train": a, "test": b, "cross_removed": int(cross.sum()), "test_final": len(te)}


class Prep:
    """Fit CHI tren train. kind='tree': ma hoa thu tu; kind='dense': one-hot + log1p + chuan hoa."""

    def __init__(self, kind: str = "tree", keep_id: bool = False):
        self.kind, self.keep_id = kind, keep_id

    def fit(self, d):
        self.feats = features(d, self.keep_id)
        self.num = [c for c in self.feats if c not in CAT_COLS]
        self.cats = {c: d[c].value_counts().loc[lambda s: s >= (1 if self.kind == "tree" else 100)].index.tolist()
                     for c in CAT_COLS}
        if self.kind == "dense":
            x = self._log(d)
            self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        return self

    def _log(self, d):
        x = d[self.num].to_numpy(np.float64)
        return np.sign(x) * np.log1p(np.abs(x))

    def transform(self, d):
        if self.kind == "tree":
            cols = [d[self.num].to_numpy(np.float32)]
            for c in CAT_COLS:
                m = {v: i for i, v in enumerate(self.cats[c])}
                cols.append(d[c].map(m).fillna(-1).to_numpy(np.float32)[:, None])
        else:
            cols = [((self._log(d) - self.mu) / self.sd).astype(np.float32)]
            for c in CAT_COLS:
                v = d[c].to_numpy()
                cols.append(np.stack([(v == k).astype(np.float32) for k in self.cats[c]], 1))
        return np.hstack(cols).astype(np.float32)

    @property
    def names(self):
        if self.kind == "tree":
            return self.num + CAT_COLS
        return self.num + [f"{c}={k}" for c in CAT_COLS for k in self.cats[c]]


def y10(d):
    return d["attack_cat"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()


def y2(d):
    return d["label"].to_numpy().astype(int)


# ------------------------------------------------------------------ metric
def metrics(y, P, binary: bool) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score)
    pred = P.argmax(1)
    K = P.shape[1]
    avg = "binary" if binary else "macro"
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
    present = [k for k in range(K) if (y == k).any()]
    if binary:
        auc, ap = roc_auc_score(y, P[:, 1]), average_precision_score(y, P[:, 1])
    else:
        auc = np.mean([roc_auc_score(y == k, P[:, k]) for k in present])
        ap = np.mean([average_precision_score(y == k, P[:, k]) for k in present])
    cm = confusion_matrix(y, pred, labels=range(K))
    return {"accuracy": accuracy_score(y, pred), "precision": pr, "recall": rc, "f1": f1,
            "macro_f1": precision_recall_fscore_support(y, pred, average="macro", zero_division=0)[2],
            "roc_auc": auc, "pr_auc": ap, "recall_per_class": (np.diag(cm) / np.maximum(cm.sum(1), 1)).tolist(),
            "cm": cm.tolist()}


def full_proba(model, X, K):
    P = model.predict_proba(X)
    out = np.zeros((len(X), K), np.float64)
    out[:, np.asarray(model.classes_).astype(int)] = P
    return out


# ------------------------------------------------------------------ hinh + bang
def style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 600, "savefig.bbox": "tight", "figure.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 12,
        "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.45, "axes.axisbelow": True,
        "legend.fontsize": 9, "pdf.fonttype": 42, "savefig.pad_inches": 0.08})


def save_fig(fig, folder: Path, name: str):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    fig.savefig(folder / f"{name}.pdf")
    plt.close(fig)
    log("  hinh:", folder.name + "/" + name)


def save_table(df: pd.DataFrame, folder: Path, name: str, title: str, note: str = "", widths=None):
    """Xuat bang: CSV + hinh PNG/PDF kieu bang bai bao."""
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
    import textwrap
    txt = [[str(v) for v in r] for r in df.to_numpy()]
    head = [str(c) for c in df.columns]
    L = [max([int(len(head[j]) * 1.2) + 1] + [len(r[j]) for r in txt]) for j in range(len(head))]
    wrap = [min(max(l, 7), 38) for l in L]
    txt = [[textwrap.fill(v, wrap[j]) for j, v in enumerate(r)] for r in txt]
    head = [textwrap.fill(h, max(wrap[j], 10)) for j, h in enumerate(head)]
    tot = sum(wrap) + 2 * len(wrap)
    W = max(7.0, tot * 0.095)
    lines = [max(c.count("\n") + 1 for c in r) for r in [head] + txt]
    H = 0.27 * sum(lines) + 0.12 * len(lines)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, H)
    xs = np.cumsum([0] + [(w + 2) / tot for w in wrap])
    y = H
    ax.plot([0, 1], [y, y], color="black", lw=1.4, clip_on=False)
    for i, (r, n) in enumerate(zip([head] + txt, lines)):
        h = 0.27 * n + 0.12
        if i and i % 2 == 0:
            ax.axhspan(y - h, y, color="#f2f4f7", zorder=0)
        for j, c in enumerate(r):
            ax.text(xs[j] + 0.006, y - h / 2, c, va="center", ha="left", fontsize=9.5,
                    fontweight="bold" if i == 0 else "normal")
        y -= h
        if i == 0:
            ax.plot([0, 1], [y, y], color="black", lw=0.8, clip_on=False)
    ax.plot([0, 1], [y, y], color="black", lw=1.4, clip_on=False)
    ax.text(0, H + 0.12, title, fontsize=11.5, fontweight="bold", va="bottom")
    if note:
        ax.text(0, y - 0.1, textwrap.fill(note, int(W * 14)), fontsize=8.5, va="top", color="#444444")
    save_fig(fig, folder, name)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def env_info():
    import platform
    from importlib import metadata
    v = {}
    for p in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "matplotlib", "shap", "pymupdf"]:
        try:
            v[p] = metadata.version(p)
        except Exception:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": os.cpu_count(), "packages": v}
