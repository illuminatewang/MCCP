#打印图像
from pathlib import Path
import json
import csv
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from medmnist import INFO

def _get_class_names(config, *, num_classes=None, classes=None):
    """
    从 MedMNIST 的 INFO 映射里取类名。支持两种用法：
      - 多标签：传 num_classes=14
      - 多类(OVR)：传 classes=[0,1,...]
    """
    label_dict = INFO[config['dataset']]['label']  # 可能是 {"0":"...", "1":"..."} 这种
    names = []
    if classes is not None:
        # 按给定 classes 的顺序返回名字
        for i in classes:
            key = str(int(i))
            names.append(label_dict.get(key, f"c{int(i)}"))
    else:
        # 0..num_classes-1
        for i in range(int(num_classes)):
            key = str(i)
            names.append(label_dict.get(key, f"c{i}"))
    return names


import numpy as np
import torchvision.transforms as transforms
def painting(config: dict,ACC,AUC,y_true,y_pred):
    # ======== 保存评估结果与 ROC 可视化 ========
    # 统一输出目录 & 命名（沿用 train.py 的模式）
    Path(config['output_path']).mkdir(parents=True, exist_ok=True)
    save_prefix = f"{config['output_path']}/{config['dataset']}_{config['img_size']}_{config['training_procedure']}_{config['architecture']}_s{config['seed']}"

    # --- 写入 metrics 到 JSON & CSV ---
    metrics = {
        "dataset": config['dataset'],
        "img_size": config['img_size'],
        "training_procedure": config['training_procedure'],
        "architecture": config['architecture'],
        "seed": int(config['seed']),
        "ACC": float(ACC),
        "AUC": float(AUC) if isinstance(AUC, (int, float)) else AUC,
    }
    # JSON
    with open(f"{save_prefix}_metrics.json", "w", encoding="utf-8") as jf:
        json.dump(metrics, jf, ensure_ascii=False, indent=2)

    # CSV（追加或新建）
    csv_path = f"{save_prefix}_metrics.csv"
    header = ["dataset", "img_size", "training_procedure", "architecture", "seed", "ACC", "AUC"]
    row = [config['dataset'], config['img_size'], config['training_procedure'], config['architecture'], config['seed'], ACC,
           AUC]
    try:
        need_header = not Path(csv_path).exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            if need_header:
                writer.writerow(header)
            writer.writerow(row)
    except PermissionError:
        print("\t[WARN] metrics.csv 正在被占用，跳过 CSV 写入。")

    # --- 绘制并保存 ROC 曲线 ---
    # 仅在非 kNN 且任务可计算 ROC 时绘图
    if config['training_procedure'] != 'kNN':
        y_true_np = y_true.cpu().numpy()
        y_pred_np = y_pred.cpu().numpy()

        try:
            if config['task'] == "multi-label, binary-class":
                # 多标签：所有类别绘制在同一张 ROC 图中
                num_classes = y_true_np.shape[1]
                class_names = _get_class_names(config, num_classes=num_classes)  # ← 新增
                plt.figure(figsize=(9, 6))  # 稍微放大一点，图例不挤

                for c in range(num_classes):
                    fpr, tpr, _ = roc_curve(y_true_np[:, c], y_pred_np[:, c])
                    roc_auc = auc(fpr, tpr)
                    label_txt = f"Class {c}: {class_names[c]} (AUC={roc_auc:.4f})"  # ← 改图例
                    plt.plot(fpr, tpr, lw=1.5, label=label_txt)

                plt.plot([0, 1], [0, 1], lw=1, linestyle="--")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve (Multi-Label)")
                # 如果太挤，可以把图例放到外面：bbox_to_anchor=(1.02,1), loc='upper left'
                plt.legend(loc="lower right", fontsize=8, ncol=1)
                plt.tight_layout()
                plt.savefig(f"{save_prefix}_roc_multilabel.png", dpi=200)
                plt.close()


            else:
                # 单标签：如果是二分类，直接画；如果是多类，做 one-vs-rest
                n_unique = len(np.unique(y_true_np.astype(int)))
                if n_unique == 2:
                    # 二分类
                    fpr, tpr, _ = roc_curve(y_true_np.ravel(),
                                            y_pred_np[:, 1].ravel() if y_pred_np.shape[1] > 1 else y_pred_np.ravel())
                    roc_auc = auc(fpr, tpr)

                    plt.figure()
                    plt.plot(fpr, tpr, lw=2, label=f"AUC={roc_auc:.4f}")
                    plt.plot([0, 1], [0, 1], lw=1, linestyle="--")
                    plt.xlabel("False Positive Rate")
                    plt.ylabel("True Positive Rate")
                    plt.title("ROC Curve")
                    plt.legend(loc="lower right")
                    plt.tight_layout()
                    plt.savefig(f"{save_prefix}_roc.png", dpi=200)
                    plt.close()

                else:
                    # 多类：one-vs-rest
                    classes = np.unique(y_true_np.astype(int)).tolist()
                    y_true_bin = label_binarize(y_true_np.astype(int), classes=classes)
                    class_names = _get_class_names(config, classes=classes)  # ← 新增

                    plt.figure(figsize=(9, 6))
                    for idx, cls in enumerate(classes):
                        fpr, tpr, _ = roc_curve(y_true_bin[:, idx], y_pred_np[:, idx])
                        roc_auc = auc(fpr, tpr)
                        name = class_names[idx]
                        plt.plot(fpr, tpr, lw=1.5, label=f"Class {cls}: {name} (AUC={roc_auc:.4f})")

                    plt.plot([0, 1], [0, 1], lw=1, linestyle="--")
                    plt.xlabel("False Positive Rate")
                    plt.ylabel("True Positive Rate")
                    plt.title("ROC Curve (One-vs-Rest)")
                    plt.legend(loc="lower right", fontsize=8, ncol=1)
                    plt.tight_layout()
                    plt.savefig(f"{save_prefix}_roc_multiclass.png", dpi=200)
                    plt.close()


        except Exception as e:
            print(f"\t[WARN] 生成 ROC 曲线失败：{e}")
    # ======== 保存评估结果与 ROC 可视化 END ========

