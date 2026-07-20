import subprocess
import time
import datetime
import os


def run_experiments_and_plot():
    total_start_time = time.time()
    print(f"🚀 [全局流水线启动] 当前时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # ==============================================================================
    # 🧪 核心实验矩阵配置 (完全保留你的原始配置)
    # ==============================================================================
    experiments = [
        # --- 【实验组 1：原四配置受控比较】 ---
        {"mode": "full", "algo": "MADDPG", "scheduler": "SUP", "desc": "Proposed (完整的解耦架构)"},
        {"mode": "pure", "algo": "MAPPO", "scheduler": "SUP", "desc": "MAPPO + SUP（内部控制）"},
        {"mode": "pure", "algo": "Pred_MADDPG", "scheduler": "SUP", "desc": "Pred-MADDPG + SUP（预测特征内部控制）"},
        {"mode": "full", "algo": "MAPPO", "scheduler": "SUP", "desc": "Full MAPPO + SUP（求解器替换）"},

        # --- 【实验组 2：正交消融实验】 ---
        {"mode": "full", "algo": "MADDPG", "scheduler": "SUP", "desc": "Proposed: 完整的耦合架构"},
        {"mode": "pure", "algo": "MADDPG", "scheduler": "SUP", "desc": "Ablation: 移除主动预测约束 (证明耦合的必要性)"},
        {"mode": "full", "algo": "RandomOffload", "scheduler": "SUP", "desc": "Ablation: 移除 RL 空间卸载 (证明 MADDPG 的必要性)"},
        {"mode": "full", "algo": "MADDPG", "scheduler": "Random", "desc": "Ablation: 移除 SUP 时间调度 (证明 SUP 的必要性)"},

        # --- 【实验组 3：基础 RL 引擎验证】 ---
        {"mode": "full", "algo": "MADDPG", "scheduler": "SUP", "desc": "RL引擎: MADDPG (Proposed)"},
        {"mode": "full", "algo": "SADDPG", "scheduler": "SUP", "desc": "RL引擎: SADDPG (单智能体)"},
        {"mode": "full", "algo": "MADQN", "scheduler": "SUP", "desc": "RL引擎: MADQN (离散值函数)"},
        {"mode": "full", "algo": "MAPPO", "scheduler": "SUP", "desc": "RL引擎: MAPPO (适配更强网络的解耦架构)"},

        # --- 【实验组 4：预测机制渐进式增益分析 (Incremental Benefit Analysis)】 ---
        # 目的：向审稿人证明“仅仅把预测结果喂给RL是不够的，必须加上蒙特卡洛约束”
        {"mode": "pure", "algo": "MADDPG", "scheduler": "SUP", "desc": "Step 0: 纯被动响应 (无任何预测先验)"},
        {"mode": "forecast", "algo": "MADDPG", "scheduler": "SUP", "desc": "Step 1: 仅状态预测 (将预测到的lambda直接喂给MADDPG)"},
        {"mode": "full", "algo": "MADDPG", "scheduler": "SUP", "desc": "Step 2: Proposed (预测 + 蒙特卡洛边界约束)"},
    ]

    print(f"📋 共加载了 {len(experiments)} 个实验任务，准备依次执行...")
    print("💡 提示: 随时可以按 Ctrl+C 中止训练，系统将保留已完成的 pkl 并安全退出！")
    print("-" * 60)

    # 记录成功跑完的任务数量
    completed_count = 0

    # 1. 自动执行所有训练队列 (外层包裹异常捕获)
    try:
        for i, exp in enumerate(experiments):
            mode = exp["mode"]
            algo = exp["algo"]
            scheduler = exp["scheduler"]
            desc = exp["desc"]

            exp_name = f"{algo}_{scheduler}"

            print(f"\n▶ [任务 {i + 1}/{len(experiments)}] 正在执行: {desc}")
            print(f"   => 参数: Mode=[{mode}], Algo=[{algo}], Scheduler=[{scheduler}]")

            algo_start = time.time()
            command = f"python train.py --mode {mode} --algo {algo} --scheduler {scheduler} --exp-name {exp_name}"

            try:
                subprocess.run(command, shell=True, check=True)
                algo_duration = time.time() - algo_start
                print(f"✅ 任务完成! 耗时: {algo_duration / 60:.2f} 分钟 | 数据已保存为 {exp_name}_{mode}_*.pkl")
                completed_count += 1

            except subprocess.CalledProcessError as e:
                print(f"❌ 训练任务崩溃！参数组合: {algo} + {scheduler} + {mode}")
                print(f"错误信息: {e}")
                print("⚠️ 为保护数据，流水线已中止当前及后续任务。")
                break  # 某个任务报错，跳出循环

    except KeyboardInterrupt:
        # 捕获用户的 Ctrl+C 动作
        print("\n\n" + "!" * 60)
        print("🛑 收到手动中断信号 (Ctrl+C)！正在安全中止流水线...")
        print(f"✅ 已经安全保留了 {completed_count} 个跑完的 case 数据。")
        print("!" * 60)

    # ==============================================================================
    # 👇 任务总结阶段与自动绘图
    # ==============================================================================
    print("\n" + "=" * 60)
    if completed_count > 0:
        print(f"🎉 训练流水线结束！本次成功跑完并保存了 {completed_count} 组强化学习数据。")
        print("尝试自动执行绘图脚本... (能自动则自动，失败则保留现场供后续手动)")
        print("=" * 60)

        try:
            if os.path.exists("plot_new.py"):
                # check=False 意味着即使单张图画失败了，也不会引发异常导致程序崩溃中止，依然会继续尝试画后面的图
                print("\n📈 [Plotting] 正在绘制: 实验组 1 (原四配置受控比较图)...")
                subprocess.run("python plot_new.py --target sota", shell=True, check=False)

                print("\n📈 [Plotting] 正在绘制: 实验组 2 (正交消融实验图)...")
                subprocess.run("python plot_new.py --target ablation", shell=True, check=False)

                print("\n📈 [Plotting] 正在绘制: 实验组 3 (RL 引擎扩展性分析图)...")
                subprocess.run("python plot_new.py --target engine", shell=True, check=False)

                print("\n📈 [Plotting] 正在绘制: 实验组 4 (预测机制渐进式增益分析图)...")
                subprocess.run("python plot_new.py --target incremental", shell=True, check=False)

                print(
                    "\n🚀 [绘图尝试结束] 请检查 learning_curves 目录！如果图表异常，说明部分 case 数据可能不够，请后续补跑或手动画图。")
            else:
                print("⚠️ 未找到 plot_new.py 文件，已跳过自动绘图，请后续手动执行。")

        except Exception as e:
            print("\n❌ 自动绘图环节执行遇到异常！现场已保留。")
            print(f"错误信息: {e}")
            print("💡 提示: 请稍后手动调用 plot_new.py 进行排查与出图。")
    else:
        print("⚠️ 还没有任何一个完整的 case 跑完，跳过绘图阶段。")

    # 统计总耗时
    total_duration = time.time() - total_start_time
    print(f"\n🏆 [流水线安全关闭] 物理机总耗时: {total_duration / 3600:.2f} 小时")
    print(f"打卡时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    run_experiments_and_plot()