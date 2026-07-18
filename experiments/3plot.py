import matplotlib.pyplot as plt
import os
import pickle
import numpy as np
import pandas as pd


def set_academic_style():
    """统一设置超大号学术绘图风格"""
    plt.style.use('seaborn-v0_8-paper')
    # 强制全局使用新罗马字体
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 32,  # 子图标题 - 显著放大
        "axes.labelsize": 28,  # 坐标轴标签 (Reward, D1等) - 显著放大
        "xtick.labelsize": 24,  # x轴刻度数字
        "ytick.labelsize": 24,  # y轴刻度数字
        "legend.fontsize": 24,  # 图例文字
        "axes.linewidth": 2.0,  # 图表边框加粗
        "lines.linewidth": 3.5,  # 线条加粗
        "lines.markersize": 10,  # 标记点放大
        "figure.dpi": 300
    })


def plot_triple_comparison(plots_dir, exp_name):
    """【图 A】算法指标对比图 - 增加标记点以区分黑白打印"""
    set_academic_style()
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))  # 稍微加高画布

    # 增加 marker 逻辑，每隔 15 个点显示一个标记
    modes = [
        ('pure', 'Pure MADDPG', '#7F8C8D', '--', 'o'),
        ('forecast', 'MADDPG + Forecast', '#E67E22', '-.', 's'),
        ('full', 'Proposed (Forecast + MC)', '#2980B9', '-', '^')
    ]

    metrics = [
        ('rewards', 'Learning Curve - Reward', 'Average Reward', axes[0]),
        ('d1', 'System Objective ($D_1$)', '$D_1$ Value', axes[1]),
        ('latency', 'System Latency', 'Latency (ms)', axes[2])
    ]

    for met_key, title, ylabel, ax in metrics:
        for mode_id, label, color, ls, mk in modes:
            path = f"{plots_dir}{exp_name}_{mode_id}_{met_key}.pkl"
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    x = np.arange(len(data)) * 100
                    smooth_data = pd.Series(data).rolling(window=10, min_periods=1).mean()
                    ax.plot(x, smooth_data, label=label, color=color,
                            linestyle=ls, marker=mk, markevery=15, linewidth=3.5)

        ax.set_title(title, fontweight='bold', pad=20)
        ax.set_ylabel(ylabel, labelpad=10)
        ax.set_xlabel('Episodes', labelpad=10)
        ax.grid(True, linestyle='--', alpha=0.6)

        if 'D1' in title or 'Latency' in title:
            ax.set_yscale('log')
        if ax == axes[0]:
            ax.legend(loc='lower right', frameon=True, edgecolor='black')

    plt.tight_layout()
    # 建议同时保存为 pdf，投稿时用 pdf 格式图片质量最高
    plt.savefig(f"{plots_dir}A_Comparative_Analysis.pdf", format='pdf', bbox_inches='tight')
    plt.savefig(f"{plots_dir}A_Comparative_Analysis.png", dpi=300, bbox_inches='tight')
    print("✅ 图 A：超大号新罗马字体与标记点已就绪。")


def plot_comparison_system_performance(plots_dir, exp_name):
    """【图 B】系统性能开销对比图 - 优化布局防止文字重叠"""
    set_academic_style()
    fig, axes = plt.subplots(1, 3, figsize=(22, 8), dpi=300)

    modes = [
        ('pure', 'Baseline (Pure MADDPG)', '#7F8C8D', '--', 'o'),
        ('forecast', 'MADDPG + Forecast', '#E67E22', '-.', 's'),
        ('full', 'Proposed (Forecast + MC)', '#2980B9', '-', '^')
    ]

    metrics = [
        ('memory', 'Memory Consumption', 'Usage (MB)', axes[0]),
        ('comm', 'Communication Overhead', 'Data (KB)', axes[1]),
        ('time', 'Training Efficiency', 'Time (s/ep)', axes[2])
    ]

    for met_key, title, ylabel, ax in metrics:
        for mode_id, label, color, lstyle, mk in modes:
            path = f"{plots_dir}{exp_name}_{mode_id}_{met_key}.pkl"
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    x = np.arange(len(data)) * 100
                    smooth_data = pd.Series(data).rolling(window=5, min_periods=1).mean()
                    ax.plot(x, smooth_data, label=label, color=color,
                            linestyle=lstyle, marker=mk, markevery=20, linewidth=3.2)

        ax.set_title(title, fontweight='bold', pad=25)
        ax.set_ylabel(ylabel, labelpad=12)
        ax.set_xlabel('Episodes', labelpad=12)
        ax.grid(True, linestyle=':', alpha=0.7)

        if ax == axes[1]:
            # 进一步放大图例并调整位置
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25),
                      ncol=3, frameon=True, edgecolor='black', fontsize=22)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.28)  # 为底部大号图例留出更多空间
    plt.savefig(f"{plots_dir}B_Comparison_System_Performance.pdf", format='pdf', bbox_inches='tight')
    plt.savefig(f"{plots_dir}B_Comparison_System_Performance.png", dpi=300, bbox_inches='tight')
    plt.show()
    print("✅ 图 B：性能对比图已导出为高清晰度 PDF。")


# 运行配置
plots_dir = "./learning_curves/二次实验备份/"
exp_name = "MADDPG"
plot_triple_comparison(plots_dir, exp_name)
plot_comparison_system_performance(plots_dir, exp_name)