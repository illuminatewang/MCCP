# -*- coding: utf-8 -*-
# 综合版：分类阳性覆盖 + 总类阳性覆盖 + 热力图
# ================================================

import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 路径与参数 =========
from viz_paths_config import (
    CP_SCOREBOARD_CSV, PER_CLASS_THR050_CSV,
    OUT_CLASS_MULTI_LINES, OUT_CLASS_HEATMAP, OUT_EACH_CLASS_LINES,
    SAVE_DPI
)
FILE_CP  = CP_SCOREBOARD_CSV
FILE_THR = PER_CLASS_THR050_CSV
OUT_SUMMARY = OUT_CLASS_MULTI_LINES
OUT_HEATMAP = OUT_CLASS_HEATMAP
OUT_DIR_EACH = OUT_EACH_CLASS_LINES


# ========= 类别定义 =========
CHEST_CLASSES = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule",
    "Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema",
    "Fibrosis","Pleural_Thickening","Hernia"
]

# ========= 工具函数 =========
def norm_key(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"^(cov@cp|pos[_\- ]?(cov|coverage)|cov|coverage)[:_\- ]*", "", s)
    s = s.replace(" ", "").replace("-", "").replace("_", "")
    alias = {"pleuralthickening": "pleural", "pleural_thickening": "pleural",
             "pleuralthick": "pleural", "cardio": "cardiomegaly"}
    return alias.get(s, s)

def pretty_name(k: str) -> str:
    mp = {
        "atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly","effusion":"Effusion",
        "infiltration":"Infiltration","mass":"Mass","nodule":"Nodule","pneumonia":"Pneumonia",
        "pneumothorax":"Pneumothorax","consolidation":"Consolidation","edema":"Edema",
        "emphysema":"Emphysema","fibrosis":"Fibrosis","pleural":"Pleural_Thickening","hernia":"Hernia"
    }
    return mp.get(k, k)

def coerce_0_1(x):
    x = pd.to_numeric(x, errors="coerce")
    if x.dropna().empty:
        return x
    if (x.dropna() > 1).mean() > 0.2:
        x = x / 100.0
    return x.clip(0, 1)

def sort_mtags(vals):
    def key(s):
        m = re.search(r"(\d+)", str(s))
        return int(m.group(1)) if m else 0
    return sorted(vals, key=key)

# ========= 读取数据 =========
cp_df = pd.read_csv(FILE_CP, sep=None, engine="python")
if "M_tag" not in cp_df.columns:
    raise ValueError("CP 文件缺少 M_tag 列")

cp_cols = [c for c in cp_df.columns if "cov@cp:" in str(c).lower()]
cp_col2k = {c: norm_key(c.split(":", 1)[1]) for c in cp_cols}
STD_KEYS_ORDER = [norm_key(c) for c in CHEST_CLASSES]  # 归一化后的标准顺序
cp_all = set(cp_col2k.values())
cp_classes = [k for k in STD_KEYS_ORDER if k in cp_all]  # 严格按标准顺序

m_order = sort_mtags(cp_df["M_tag"].unique())

# 读取 0.5 阈值
thr_df = pd.read_csv(FILE_THR, sep=None, engine="python")
cols_lower = [c.lower() for c in thr_df.columns]
if "class" not in cols_lower:
    thr_df = thr_df.rename(columns={thr_df.columns[0]: "class"})
if "coverage" not in cols_lower:
    thr_df = thr_df.rename(columns={thr_df.columns[-1]: "coverage"})
thr_df["__k__"] = thr_df["class"].map(norm_key)
thr_df["coverage"] = coerce_0_1(thr_df["coverage"])
thr_series = thr_df.set_index("__k__")["coverage"]

# ========= 构造数据结构 =========
series_map = {}  # {"M01": [...], ..., "threshold:0.50": [...]}
for m in m_order:
    row = cp_df.loc[cp_df["M_tag"] == m]
    if row.empty:
        continue
    row = row.iloc[0]
    y = []
    for k in cp_classes:
        cols_k = [c for c in cp_cols if cp_col2k[c] == k]
        v = np.nan
        if cols_k:
            v = pd.to_numeric(row[cols_k[0]], errors="coerce")
        y.append(v)
    series_map[str(m)] = coerce_0_1(pd.Series(y)).tolist()

y_thr = [float(thr_series.get(k, np.nan)) for k in cp_classes]
series_map["Thr@0.50"] = y_thr

# ========= 1️⃣ 每个类别独立折线图 =========
os.makedirs(OUT_DIR_EACH, exist_ok=True)
def plot_one_class(k: str):
    m_order_full = list(m_order) + ["thr@0.50"]
    y_cp = []
    for m in m_order:
        col = [c for c, ck in cp_col2k.items() if ck == k]
        val = np.nan
        if col:
            val = cp_df.loc[cp_df["M_tag"] == m, col[0]].values[0]
        y_cp.append(pd.to_numeric(val, errors="coerce"))
    y_cp = coerce_0_1(pd.Series(y_cp)).tolist()
    y_cp.append(float(thr_series.get(k, np.nan)))
    x_labels = list(m_order) + ["thr@0.50"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.arange(len(x_labels)), y_cp, marker="o", linewidth=1.8)
    ax.set_title(f"Coverage over M01–M14 and thr@0.50 · {pretty_name(k)}")
    ax.set_xlabel("Calibration setting")
    ax.set_ylabel("Coverage (0–1)")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=28, ha="right")
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.35)
    for xi, yi in zip(np.arange(len(x_labels)), y_cp):
        if pd.notna(yi):
            ax.text(xi, yi + 0.02, f"{yi:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR_EACH, f"line_coverage_{k}.png"), bbox_inches="tight", dpi=SAVE_DPI)
for k in cp_classes:
    plot_one_class(k)

# ========= 2️⃣ 汇总折线图（所有类别） =========
x_labels = [pretty_name(k) for k in cp_classes]
x = np.arange(len(x_labels))
fig, ax = plt.subplots(figsize=(12, 6))
cmap = plt.get_cmap("tab20", len(m_order) + 1)
series_names = list(m_order) + ["Thr@0.50"]
f = 0
for i, name in enumerate(series_names):
    f+=1
    if f>5:
        break
    yvals = series_map.get(str(name), None)
    if yvals is None:
        continue
    ax.plot(x, yvals, marker="o", linewidth=1.4, alpha=0.95, label=str(name), color=cmap(i))
ax.set_title("Per-Class Coverage · Lines = M01–M14 & Thr@0.50")
ax.set_xlabel("Class")
ax.set_ylabel("Coverage (0–1)")
ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=28, ha="right")
ax.set_ylim(0, 1)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(ncol=1, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.)
fig.tight_layout()
fig.savefig(OUT_SUMMARY, bbox_inches="tight", dpi=SAVE_DPI)

# ========= 3️⃣ 热力图（含 Thr@0.50 行，>0.9 白圈） =========
heat_mat = []
heat_rows = []
thr_vals = series_map.get("Thr@0.50", None)
if thr_vals is not None:
    heat_mat.append(thr_vals)
    heat_rows.append("Thr@0.50")
for name in list(m_order):
    yvals = series_map.get(str(name), None)
    if yvals is None:
        continue
    heat_mat.append(yvals)
    heat_rows.append(str(name))
heat_mat = np.array(heat_mat)

fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(heat_mat, aspect="auto", cmap="viridis", origin="upper")
cb = fig.colorbar(im, ax=ax, pad=0.01)
cb.set_label("Coverage (0–1)")
ax.set_title("Per-Class Coverage Heatmap (Thr@0.50 + M01–M14)")
ax.set_xlabel("Class")
ax.set_ylabel("M tag")
ax.set_xticks(np.arange(len(x_labels)))
ax.set_xticklabels(x_labels, rotation=28, ha="right", fontsize=9)
ax.set_yticks(np.arange(len(heat_rows)))
ax.set_yticklabels(heat_rows, fontsize=9)

# 标记覆盖率 > 0.9 的格子
threshold = 0.85
for r in range(heat_mat.shape[0]):
    for c in range(heat_mat.shape[1]):
        val = heat_mat[r, c]
        if not np.isnan(val) and val > threshold:
            ax.scatter(c, r, s=55, facecolors="none", edgecolors="w", linewidths=1.6)

# 加强分隔线
for y in np.arange(0.5, len(heat_rows), 1.0):
    ax.axhline(y, color="white", linewidth=0.7, alpha=0.8)
fig.tight_layout()
fig.savefig(OUT_HEATMAP, bbox_inches="tight", dpi=SAVE_DPI)
# 不调用 plt.show()
