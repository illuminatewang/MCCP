# -*- coding: utf-8 -*-
# 读取 cp_scoreboard.csv，分别画：
# 1) pos_coverage 柱状图（y 轴 0.85~0.95）
# 2) mean_set_size 柱状图（y 轴 6~9）
# 解决 x 轴标签重叠：自动把括号前换行 + 调小字号 + 加大底部留白
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from viz_paths_config import (
    CP_SCOREBOARD_CSV, OUT_BAR_POS_COV, OUT_BAR_MSS,
    SAVE_DPI, FIGSIZE_BARS
)
FILE_CP = CP_SCOREBOARD_CSV
OUT1 = OUT_BAR_POS_COV
OUT2 = OUT_BAR_MSS
FIGSIZE = FIGSIZE_BARS

# 目标 y 轴范围
YLIM_POS = (0.88, 0.92)
YLIM_MSS = (6, 9.5)

def setup_font():
    plt.rcParams["font.sans-serif"] = ["SimSun","Microsoft YaHei","SimHei","Arial"]
    plt.rcParams["axes.unicode_minus"] = False

def sort_mtags(vals):
    def key(s):
        m = re.search(r"(\d+)", str(s))
        return int(m.group(1)) if m else 0
    return sorted(vals, key=key)

def annotate_values_on_bars(ax, fmt="{:.3f}", pad_frac=0.02):
    """把数值标在柱顶，且避免超出坐标上限"""
    ymin, ymax = ax.get_ylim()
    rng = ymax - ymin
    for p in ax.patches:
        h = p.get_height()
        if np.isnan(h):
            continue
        x = p.get_x() + p.get_width()/2
        y = min(h + pad_frac*rng, ymax - 0.01*rng)
        ax.text(x, y, fmt.format(h), ha="center", va="bottom", fontsize=9, rotation=0, clip_on=False)

def find_col(cols, candidates):
    low = [c.lower() for c in cols]
    for cand in candidates:
        if cand in low:
            return cols[low.index(cand)]
    for i, c in enumerate(low):
        if any(k in c for k in candidates):
            return cols[i]
    raise KeyError(f"未找到列：{candidates}")

def wrap_m_labels(labels):
    """把 '(XXXX)' 前替换为换行，缩短单行长度"""
    out = []
    for s in labels:
        s = str(s)
        s = re.sub(r"\s*\(", "\n(", s)  # 在括号前换行
        out.append(s)
    return out

# ===== 读数据 =====
setup_font()
df = pd.read_csv(FILE_CP, sep=None, engine="python")

m_col = find_col(df.columns, ["m_tag", "m", "m-id"])
pos_cov_col = find_col(df.columns, ["pos_coverage", "poscov", "pos_cov"])
mss_col = find_col(df.columns, ["mean_set_size", "meansetsize", "mss"])

df_small = df[[m_col, pos_cov_col, mss_col]].copy()
m_order = sort_mtags(df_small[m_col].unique())
df_small[m_col] = pd.Categorical(df_small[m_col], categories=m_order, ordered=True)
df_small = df_small.sort_values(m_col)

df_small[pos_cov_col] = pd.to_numeric(df_small[pos_cov_col], errors="coerce")
df_small[mss_col] = pd.to_numeric(df_small[mss_col], errors="coerce")

x_labels_raw = df_small[m_col].astype(str).tolist()
x_labels = wrap_m_labels(x_labels_raw)
x = np.arange(len(x_labels))

# ===== 图1：pos_coverage 柱状图（y 轴 0.85~0.95）=====
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.bar(x, df_small[pos_cov_col].values, width=0.65)
ax.set_title("Positive-class Coverage by M")
ax.set_xlabel("M tag")
ax.set_ylabel("Coverage (0–1)")
ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=0, ha="center", fontsize=9)
ax.set_ylim(*YLIM_POS)                         # 指定范围
ax.grid(axis="y", linestyle="--", alpha=0.3)

# 🔸 添加目标线（黄色 0.90）
target = 0.90
ax.axhline(y=target, color="gold", linestyle="--", linewidth=2, label=f"Target = {target:.2f}")
ax.legend(loc="upper left", frameon=False, fontsize=9)

plt.subplots_adjust(bottom=0.22)               # 增加底部空间，避免重叠
annotate_values_on_bars(ax, fmt="{:.3f}")
fig.tight_layout()
fig.savefig(OUT1, bbox_inches="tight", dpi=SAVE_DPI)

# ===== 图2：mean_set_size 柱状图（y 轴 6~9）=====
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.bar(x, df_small[mss_col].values, width=0.65)
ax.set_title("Mean Set Size by M")
ax.set_xlabel("M tag")
ax.set_ylabel("Mean Set Size")
ax.set_xticks(x)
ax.set_xticklabels(x_labels, rotation=0, ha="center", fontsize=9)
ax.set_ylim(*YLIM_MSS)                         # 指定范围
ax.grid(axis="y", linestyle="--", alpha=0.3)
plt.subplots_adjust(bottom=0.22)
annotate_values_on_bars(ax, fmt="{:.2f}")
fig.tight_layout()
fig.savefig(OUT2, bbox_inches="tight", dpi=SAVE_DPI)

# 不调用 plt.show()
