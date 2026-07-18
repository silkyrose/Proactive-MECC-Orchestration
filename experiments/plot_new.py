import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import matplotlib.ticker as ticker

def set_academic_style():
    """统一设置顶级学术期刊的绘图风格"""
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 26,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 20,
        "axes.linewidth": 2.5,
        "lines.linewidth": 3.5,
        "lines.markersize": 12,
        "figure.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.5,
        "grid.linestyle": "--"
    })


# 修改函数签名，增加 inset_metrics 参数，默认给 d1 和 latency 开启画中画
def render_plot(plots_dir, config_list, filename_prefix, inset_metrics=['d1', 'latency', 'tardiness', 'rewards']):
    """通用的绘图核心引擎 (升级为 2x2 田字格布局)"""
    set_academic_style()
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    metrics = [
        ('latency', 'System Latency', 'Latency (ms)', axes[0]),
        ('d1', 'System Objective ($D_1$)', '$D_1$ Value', axes[1]),
        ('tardiness', 'Soft Deadline Tardiness Penalty', 'Penalty Cost', axes[2]),
        ('rewards', 'Algorithm Convergence', 'Average Reward', axes[3])
    ]

    for met_key, title, ylabel, ax in metrics:
        axins = None
        # 【核心修改】：通过配置列表来判断是否激活画中画
        if met_key in inset_metrics:
            # 统一在右上角创建画中画
            axins = ax.inset_axes([0.5, 0.45, 0.45, 0.45])
        # 🟢 ADD THIS: Limit x-axis ticks to a maximum of 10 for the main subplots
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=10))
        # =========================================================
        # 👇👇👇 把丢失的真正读取文件和画线的代码补回来 👇👇👇
        # =========================================================
        for exp_prefix, exp_mode, label, color, ls, mk, z_order in config_list:
            path = f"{plots_dir}{exp_prefix}_{exp_mode}_{met_key}.pkl"

            if os.path.exists(path):
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    x = np.arange(len(data)) * 100  # 横坐标转换
                    smooth_data = pd.Series(data).rolling(window=10, min_periods=1).mean()
                    if met_key == 'latency':
                        smooth_data = smooth_data * 1000.0
                    # 动态设定线宽、样式和标记错位
                    current_lw = 3.5
                    current_markevery = 15
                    current_ls = ls

                    # 针对重合的两根线做特殊视觉处理
                    if 'MADDPG_SUP' in exp_prefix:
                        current_lw = 6.0  # 把它作为底轨，画得非常粗
                        current_markevery = (0, 15)  # 标记点从第 0 个开始
                    elif 'MAPPO_SUP' in exp_prefix:
                        current_lw = 2.0  # 把它作为内轨，画得细一点
                        current_markevery = (7, 15)  # 标记点错开，从第 7 个开始
                        current_ls = '--'  # 强制变成虚线，露出底下的橙色
                    # 1. 在主图上画线
                    ax.plot(x, smooth_data, label=label, color=color,
                            linestyle=current_ls, marker=mk, markevery=current_markevery,
                            linewidth=current_lw, zorder=z_order)

                    # 2. 如果激活了画中画，也把线画进画中画里
                    if axins is not None:
                        axins.plot(x, smooth_data, color=color, linestyle=current_ls,
                                   marker=mk, markevery=current_markevery, linewidth=2.5, zorder=z_order)
            else:
                print(f"⚠️ 警告: 找不到数据文件 -> {path}")

            # 【核心修改】：不同指标的画中画，Y轴缩放范围不同，需要动态判断
            if axins is not None:
                axins.set_xlim(5000, 8000)  # 统一聚焦最后 3000 个 Episode
                axins.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=5))

                if met_key == 'd1':
                    axins.set_ylim(-0.0002, 0.005)
                elif met_key == 'latency':
                    axins.set_ylim(0, 5)
                elif met_key == 'tardiness':
                    # 针对 Tardiness 增加极小范围的画中画，完美展示 "near-zero" 惩罚
                    axins.set_ylim(-0.0005, 0.005)
                elif met_key == 'rewards':
                    # 将 Rewards 的画中画极限缩小到稳态收敛区，暴露离散与单智能体的微小差距
                    axins.set_ylim(3390, 3415)

                axins.spines['top'].set_visible(False)
                axins.spines['right'].set_visible(False)
                axins.tick_params(axis='both', which='major', labelsize=14)
                axins.grid(True, alpha=0.3, linestyle=":")
                ax.indicate_inset_zoom(axins, edgecolor="black", alpha=0.4)

        if 'Latency' in title or 'Tardiness' in title:
            ax.set_ylim(bottom=0)

        if ax == axes[0]:
            ax.legend(loc='upper right', frameon=True, framealpha=0.8,
                      edgecolor='none', fontsize=18)
        ax.set_title(title, fontweight='bold', pad=15)
        ax.set_xlabel('Episodes', labelpad=10)
        ax.set_ylabel(ylabel, labelpad=10)

    plt.tight_layout()
    pdf_path = f"{plots_dir}{filename_prefix}.pdf"
    png_path = f"{plots_dir}{filename_prefix}.png"
    # Add this before plt.savefig()
    plt.gca().xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=10))
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
    plt.savefig(png_path, dpi=300)
    # plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"✅ 图表生成完毕！\nPDF已保存至: {pdf_path}")


def plot_group1_sota(plots_dir):
    """【实验组 1】SOTA 究极对决 (结合 full 和 pure 模式)"""
    print("正在生成 SOTA 究极对决图表...")
    config = [
        ('MAPPO_SUP', 'pure', 'SOTA 1 (MAPPO + SUP)', '#00A087', '--', 'o', 2),
        ('Pred_MADDPG_SUP', 'pure', 'SOTA 2 (Pred_MADDPG + SUP)', '#4DBBD5', '-.', 's', 3),
        ('MADDPG_SUP', 'full', 'Proposed (MADDPG + SUP)',  '#E64B35', '-', '*', 4),
        ('MAPPO_SUP', 'full', 'Proposed (MAPPO Variant)', '#F39C12', ':', '^', 5)
    ]
    render_plot(plots_dir, config, "Group1_SOTA_Comparison")


def plot_group2_ablation(plots_dir):
    """
    【实验组 2】正交消融实验 (控制变量法)
    逻辑说明：以 Proposed (full + MADDPG + SUP) 为基准，每次仅移除一个核心模块。
    """
    print("正在生成 正交消融 图表...")
    config = [
        # 参数结构: (文件前缀[Algo_Scheduler], 模式[Mode], 图例名称, 颜色, 线型, 标记点, 层级)
        # 1. Ablation 1: 移除主动预测约束 (证明耦合的必要性)
        # -> Mode 降级为 pure，算法和调度器保持 MADDPG + SUP
        ('MADDPG_SUP', 'pure', 'Ablation 1: No Proactive Bounding (Pure)', '#7F8C8D', ':', 'x', 1),
        # 2. Ablation 2: 移除 RL 空间卸载 (证明 MADDPG 的必要性)
        # -> Algo 降级为 RandomOffload，Mode 和调度器保持 full + SUP
        ('RandomOffload_SUP', 'full', 'Ablation 2: No RL Offloading (Random Space)', '#4DBBD5', '--', 's', 2),
        # 3. Ablation 3: 移除 SUP 时间调度 (证明 SUP 的必要性)
        # -> Scheduler 降级为 Random，Mode 和算法保持 full + MADDPG
        ('MADDPG_Random', 'full', 'Ablation 3: No SUP Scheduling (Random Time)', '#00A087', '-.', 'o', 3),
        # 4. Proposed: 完整的耦合架构
        # -> 全部开启满配：full + MADDPG + SUP
        ('MADDPG_SUP', 'full', 'Proposed: Coupled Architecture', '#E64B35', '-', '^', 4)
    ]

    render_plot(plots_dir, config, "Group2_Orthogonal_Ablation")


def plot_group3_engine(plots_dir):
    """
    【实验组 3】RL 引擎扩展性分析 (Engine Validation)
    逻辑说明：所有引擎统一在 full + SUP 的最强辅助下运行，以此评估不同 RL 算法的上限。
    """
    print("正在生成 实验组 3 (RL 引擎验证) 图表...")
    config = [
        # (文件前缀[Algo_Scheduler], 模式[Mode], 图例名称, 颜色, 线型, 标记点, 层级)
        # 1. 离散动作空间的古早基线
        ('MADQN_SUP', 'full', 'MADQN (Discrete Baseline)', '#7F8C8D', ':', 'x', 1),
        # 2. 缺乏多智能体协作的单智能体基线
        ('SADDPG_SUP', 'full', 'SADDPG (Independent Agents)', '#4DBBD5', '--', 's', 2),
        # 3. 本文主推的核心引擎
        ('MADDPG_SUP', 'full', 'MADDPG (Proposed Engine)', '#E64B35', '-', '^', 4),
        # 4. 证明解耦架构普适性的最强引擎扩展
        ('MAPPO_SUP', 'full', 'MAPPO (Solver Variant)', '#00A087', '-.', 'o', 3)
    ]
    render_plot(plots_dir, config, "Group3_Engine_Validation")


def plot_group4_incremental(plots_dir):
    """
    【实验组 4】预测机制渐进式增益分析 (Incremental Benefit Analysis)
    逻辑说明：算法和调度器固定为 MADDPG + SUP，逐步开启先验信息，向审稿人证明 MC 约束的决定性作用。
    """
    print("正在生成 实验组 4 (渐进式增益分析) 图表...")
    config = [
        # (文件前缀[Algo_Scheduler], 模式[Mode], 图例名称, 颜色, 线型, 标记点, 层级)

        # Step 0: 毫无先验信息的“瞎子”模式
        ('MADDPG_SUP', 'pure', 'Step 0: Pure MADDPG (No Prior)', '#7F8C8D', ':', 'x', 1),

        # Step 1: 只告诉它未来需求，但不给安全边界 (展示状态抖动的负面影响)
        ('MADDPG_SUP', 'forecast', 'Step 1: MADDPG + Forecast Only', '#E67E22', '--', 's', 2),

        # Step 2: 完整的双时间尺度状态约束 (体现帕累托最优)
        ('MADDPG_SUP', 'full', 'Step 2: Proposed (Forecast + MC Bounding)', '#E64B35', '-', '^', 3)
    ]
    render_plot(plots_dir, config, "Group4_Incremental_Analysis")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot algorithm comparison results")
    # 【修复】：在 choices 里补上 "incremental"
    parser.add_argument("--target", type=str, required=True,
                        choices=["sota", "ablation", "engine", "incremental"],
                        help="Which graph to plot")
    args = parser.parse_args()

    data_dir = "./learning_curves/"

    if not os.path.exists(data_dir):
        print(f"⚠️ 找不到数据文件夹 {data_dir}，请先运行实验！")
    else:
        if args.target == "sota":
            plot_group1_sota(data_dir)
        elif args.target == "ablation":
            plot_group2_ablation(data_dir)
        elif args.target == "engine":
            plot_group3_engine(data_dir)
        elif args.target == "incremental":  # 统一用小写
            plot_group4_incremental(data_dir)
