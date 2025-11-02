# -*- coding: utf-8 -*-
# 任务整合：
# 1) 读取 14 个目录下的 per_sample_predictions_withCP.csv，统计 num_pos_pred@CP
# 2) 为每个 M 画单独折线图
# 3) 汇总画一张所有 M 的总折线图（图例带众数）
# 4) 汇总生成热力图（x=预测集大小, y=M01–M14, 颜色=图片数量）
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from viz_paths_config import (
    path_of_m, PER_SAMPLE_FILENAME,
    OUT_EACH_M_LINES, OUT_SUMMARY_PREDSET_LINES, OUT_HEAT_PREDSET,
    SAVE_DPI, NORMALIZE, FIGSIZE_SINGLE, FIGSIZE_SUMMARY, FIGSIZE_HEATMAP,
    NUM_POS_PRED_COL
)



plt.rcParams["font.sans-serif"] = ["SimSun","Microsoft YaHei","SimHei","Arial"]
plt.rcParams["axes.unicode_minus"] = False


# ===== 工具函数 =====
def m_label(i: int) -> str:
    # if i == 1:  return "M01 (STANDERD)"
    # if i == 14: return "M14 (CLASSWISE)"
    return f"M{i:02d}"

def read_counts_for_M(i: int):
    """读取第 i 个 M，返回(label, x_vals, y_counts填零) 和 mode_size, mode_count"""
    path = os.path.join(path_of_m(i), PER_SAMPLE_FILENAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺少文件：{path}")
    df = pd.read_csv(path, sep=None, engine="python")

    col = (NUM_POS_PRED_COL if NUM_POS_PRED_COL in df.columns
           else {c.lower(): c for c in df.columns}[NUM_POS_PRED_COL.lower()])

    s = pd.to_numeric(df[col], errors="coerce").dropna().astype(int)
    s = s[(s >= 1) & (s <= 14)]
    counts = s.value_counts().reindex(range(1, 15), fill_value=0).sort_index()

    full_index = pd.Index(range(1, 15), name="size")
    counts = counts.reindex(full_index, fill_value=0)
    mode_size = int(counts.idxmax())
    mode_count = int(counts.max())
    return m_label(i), counts.index.to_numpy(), counts.values.astype(int), mode_size, mode_count

def plot_single(label: str, x_vals, y_vals):
    os.makedirs(OUT_EACH_M_LINES, exist_ok=True)
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)
    ax.plot(x_vals, y_vals, marker="o", linewidth=1.8)
    ax.set_title(f"Prediction Set Size Distribution · {label}")
    ax.set_xlabel("Prediction set size")
    ax.set_ylabel("Number of images")
    ax.set_xticks(range(1, 15))
    ax.grid(True, linestyle="--", alpha=0.35)
    for xv, yv in zip(x_vals, y_vals):
        ax.text(xv, yv, str(int(yv)), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out_path = os.path.join(OUT_EACH_M_LINES, f"line_predset_{label.replace(' ', '').replace('(', '_').replace(')', '')}.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=SAVE_DPI)

# ============================================================
# ✅ 第一部分：每个 M 单独折线 + 汇总折线图
# ============================================================
all_lines = []
for i in range(1, 15):
    lbl, x_vals, y_vals, mode_size, mode_count = read_counts_for_M(i)
    plot_single(lbl, x_vals, y_vals)
    plot_lbl = f"{lbl} · mode={mode_size}"
    all_lines.append((plot_lbl, x_vals, y_vals))

# 汇总折线图
fig, ax = plt.subplots(figsize=FIGSIZE_SUMMARY)
cmap = plt.get_cmap("tab20", len(all_lines))
for idx, (label, x_vals, y_vals) in enumerate(all_lines):
    ax.plot(x_vals, y_vals, marker="o", linewidth=1.6, alpha=0.95, label=label, color=cmap(idx))

ax.set_title("Prediction Set Size Distribution · M01–M14")
ax.set_xlabel("Prediction set size")
ax.set_ylabel("Number of images")
ax.set_xticks(range(1, 15))
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(ncol=1, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0.)
fig.tight_layout()
fig.savefig(OUT_SUMMARY_PREDSET_LINES, bbox_inches="tight", dpi=SAVE_DPI)

# ============================================================
# ✅ 第二部分：热力图（x=预测集大小, y=M01–M14, 颜色=图片数量）
# ============================================================
# 汇总为矩阵
mat = np.vstack([read_counts_for_M(i)[2] for i in range(1, 15)])  # shape=(14,14)
row_labels = [m_label(i) for i in range(1, 15)]
col_labels = [str(k) for k in range(1, 15)]

if NORMALIZE:
    mat_disp = mat / mat.sum(axis=1, keepdims=True).clip(min=1) * 100.0
else:
    mat_disp = mat.astype(float)

# 绘制热力图
fig, ax = plt.subplots(figsize=FIGSIZE_HEATMAP)
im = ax.imshow(mat_disp, aspect="auto", cmap="viridis", origin="upper")

cb = fig.colorbar(im, ax=ax, pad=0.01)
cb.set_label("% of images" if NORMALIZE else "Number of images")

ax.set_title("Prediction Set Size Distribution (Heatmap)", fontsize=13)
ax.set_xlabel("Prediction set size")
ax.set_ylabel("M tag")
ax.set_xticks(np.arange(14))
ax.set_xticklabels(col_labels)
ax.set_yticks(np.arange(14))
ax.set_yticklabels(row_labels)

# 标记众数（数量最多的预测集大小）
for r in range(mat.shape[0]):
    c = int(np.argmax(mat[r]))
    ax.scatter(c, r, s=65, facecolors="none", edgecolors="w", linewidths=1.8)

# 行分隔线
for y in np.arange(0.5, len(row_labels), 1.0):
    ax.axhline(y, color="white", linewidth=0.7, alpha=0.8)

fig.tight_layout()
fig.savefig(OUT_HEAT_PREDSET,        bbox_inches="tight", dpi=SAVE_DPI)
# 不调用 plt.show()
