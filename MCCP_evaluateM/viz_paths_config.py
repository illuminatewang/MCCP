# viz_paths_config.py
# -*- coding: utf-8 -*-
import os

# —— 数据根路径（按你现在的目录命名）——
PROJECT_ROOT = os.path.abspath(".")  # 你也可以改成绝对路径
RESULT_ROOT  = os.path.join(PROJECT_ROOT, "result_densenet121_a015")

# —— 输入文件 ——
# 每个 M 的预测集文件：{RESULT_ROOT}/Mxx/chestmnist_..._per_sample_predictions_withCP.csv
M_SUBDIR_FMT         = "M{idx:02d}"
PER_SAMPLE_FILENAME  = "chestmnist_28_endToEnd_densenet121_s9930641_per_sample_predictions_withCP.csv"
# 列名：每张图的预测集大小
NUM_POS_PRED_COL = "num_pos_pred@CP"

# CP 评分总表（含 pos_coverage / mean_set_size）
CP_SCOREBOARD_CSV    = os.path.join(RESULT_ROOT, "chestmnist_28_endToEnd_densenet121_s9930641_cp_scoreboard.csv")
# 0.50 阈值的“按类覆盖率”CSV
PER_CLASS_THR050_CSV = os.path.join(RESULT_ROOT, "chestmnist_28_endToEnd_densenet121_s9930641_per_class_thr0.50_coverage.csv")

# —— 输出根目录（所有图都放这里的子目录）——
OUT_ROOT = os.path.join(PROJECT_ROOT, "figs_a015")
os.makedirs(OUT_ROOT, exist_ok=True)

# 子目录（按功能分）
OUT_EACH_M_LINES      = os.path.join(OUT_ROOT, "eachM_predset_lines")       # 每个M的预测集大小折线
OUT_EACH_CLASS_LINES  = os.path.join(OUT_ROOT, "eachClass_cov_lines")       # 每个“类别”的覆盖率折线
os.makedirs(OUT_EACH_M_LINES, exist_ok=True)
os.makedirs(OUT_EACH_CLASS_LINES, exist_ok=True)

# —— 统一的输出文件名 ——
OUT_SUMMARY_PREDSET_LINES = os.path.join(OUT_ROOT, "predset_lines_summary.png")
OUT_HEAT_PREDSET          = os.path.join(OUT_ROOT, "predset_size_heatmap.png")
OUT_BAR_POS_COV           = os.path.join(OUT_ROOT, "bar_pos_coverage_by_M.png")
OUT_BAR_MSS               = os.path.join(OUT_ROOT, "bar_mean_set_size_by_M.png")
OUT_CLASS_MULTI_LINES     = os.path.join(OUT_ROOT, "multi_line_coverage_by_class_M01_M14_thr050.png")
OUT_CLASS_HEATMAP         = os.path.join(OUT_ROOT, "Per-Class_Coverage_Heatmap_Thr0.50_M01-M14.png")

# —— 统一的绘图参数 ——
SAVE_DPI  = 300
NORMALIZE = False   # 热力图是否行归一化为百分比
FIGSIZE_SINGLE    = (7.5, 4.5)
FIGSIZE_SUMMARY   = (11, 6)
FIGSIZE_HEATMAP   = (10, 7)
FIGSIZE_BARS      = (12, 4.8)

# 便利函数
def path_of_m(idx: int) -> str:
    """返回某个 Mxx 目录的绝对路径"""
    return os.path.join(RESULT_ROOT, M_SUBDIR_FMT.format(idx=idx))
