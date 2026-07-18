import subprocess
import os
import time

# 配置
modes = ["pure", "forecast", "full"]
# modes = ["full"]
exp_name = "MADDPG"
plots_dir = "./learning_curves/"
num_episodes = 8000


def run_experiments():
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    for mode in modes:
        print(f"\n>>> 正在启动实验模式: {mode} ...")
        # 使用 sys.executable 确保使用当前的 python 环境
        import sys
        cmd = [
            sys.executable, "train.py",
            "--mode", mode,
            "--exp-name", exp_name,
            "--num-episodes", str(num_episodes),
            "--plots-dir", plots_dir
        ]

        # 执行并等待
        process = subprocess.Popen(cmd)
        process.wait()
        print(f">>> 模式 {mode} 实验完成。")
        time.sleep(5)  # 给系统一点喘息时间清理显存

    print("\n>>> 所有实验已完成，正在生成三线对比图...")
    # 延迟导入，确保文件已经生成
    from train import plot_triple_comparison, get_mc_forecast_data

    # 获取基准分用于绘图（或者直接填你之前跑出的常数）
    _, mc_u = get_mc_forecast_data()
    plot_triple_comparison(plots_dir, exp_name)


if __name__ == "__main__":
    run_experiments()