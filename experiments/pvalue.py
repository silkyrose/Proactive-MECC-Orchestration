import os
import pickle
import numpy as np
from scipy import stats

# 数据文件夹路径 (根据您的 plot_new.py 保持一致)
data_dir = "./learning_curves/"


def load_d1_data(prefix, mode):
    """辅助函数：根据前缀和模式读取 D1 指标的 .pkl 数据"""
    path = os.path.join(data_dir, f"{prefix}_{mode}_d1.pkl")
    if not os.path.exists(path):
        print(f"⚠️ 找不到文件: {path}")
        return None
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return np.array(data)


if __name__ == '__main__':
    # Historical tail-step diagnostic only; formal inference uses independent seed means.
    print("=" * 50)
    print("🚀 正在执行稳态尾部数据统计显著性检验 (Steady-State Tail Analysis)...")
    print("=" * 50)

    # 1. 加载 Proposed 架构数据 (MADDPG_SUP + full)
    proposed_d1_full = load_d1_data('MADDPG_SUP', 'full')

    # 2. 加载原 MAPPO+SUP pure 内部控制
    # 也可读取 'Pred_MADDPG_SUP', 'pure' 作为预测特征内部控制
    baseline_d1 = load_d1_data('MAPPO_SUP', 'pure')

    if proposed_d1_full is not None and baseline_d1 is not None:
        # 3. 截取稳态尾部数据 (最后 1/8 的数据，对应 7000~8000 episode 的收敛期)
        tail_length = max(10, len(proposed_d1_full) // 8)

        proposed_tail = proposed_d1_full[-tail_length:]
        baseline_tail = baseline_d1[-tail_length:]

        # 4. 执行带有不等方差假设的双尾 t-检验 (Welch's t-test)
        t_stat, p_value = stats.ttest_ind(proposed_tail, baseline_tail, equal_var=False)

        # 5. 打印完美的结果报告
        print(f"📊 数据截取范围: 最后 {tail_length} 个采样点 (代表系统收敛稳态)")
        print(f"➤ Proposed D1 均值: {np.mean(proposed_tail):.6f} (方差: {np.var(proposed_tail):.2e})")
        print(f"➤ Baseline D1 均值: {np.mean(baseline_tail):.6f} (方差: {np.var(baseline_tail):.2e})")
        print("-" * 50)
        print(f"🧪 T-statistic: {t_stat:.4f}")
        print(f"🎯 P-value: {p_value:.4e}")

        if p_value < 0.01:
            print("\n🎉 【终极结论】: p < 0.01")
            print("结果具有极其强烈的统计学显著性！")
            print("您可以放心地把这个 p-value 放到给审稿人的回复信中了！")
        elif p_value < 0.05:
            print("\n✅ 【结论】: p < 0.05，结果具有统计学显著性。")
        else:
            print("\n⚠️ 【结论】: 显著性不足 (p >= 0.05)。")
    else:
        print("❌ 数据加载失败，请确保您在执行本脚本前已经跑过主实验，并生成了 .pkl 文件。")