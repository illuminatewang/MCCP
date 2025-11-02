import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV文件
csv_path = "./result_densenet121_d1-0.5_val-0.2_a-0.1/chestmnist_28_endToEnd_densenet121_s9930641_per_sample_predictions.csv"
df = pd.read_csv(csv_path).reset_index().rename(columns={"index": "idx"})

# 创建掩码
mask_pos = df["true:hernia"] == 1
mask_neg = df["true:hernia"] == 0

# 绘图
plt.figure(figsize=(10, 5), dpi=120)

# 阴性样本（小点）
plt.scatter(
    df.loc[mask_neg, "idx"],
    df.loc[mask_neg, "prob:hernia"],
    s=10,
    alpha=0.6,
    label="hernia:false"
)

# 阳性样本（放大，强调）
plt.scatter(
    df.loc[mask_pos, "idx"],
    df.loc[mask_pos, "prob:hernia"],
    s=70,
    alpha=0.85,
    linewidths=0.6,
    label="hernia:true",
    zorder=3
)

# 图形设置
plt.xlabel("Sample Index")
plt.ylabel("Probability: hernia")
plt.title("Hernia Probability by Index")
plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
plt.legend()
plt.tight_layout()

# 保存结果
plt.savefig("hernia_prob_scatter_emphasize_positives.png", bbox_inches="tight")
plt.show()
