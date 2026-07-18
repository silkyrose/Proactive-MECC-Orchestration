import argparse
import numpy as np
import tensorflow.compat.v1 as tf
import time
import pickle
import os
import warnings
import pandas as pd
from prophet import Prophet
import math
import matplotlib.pyplot as plt
import maddpg.common.tf_util as U
from maddpg.trainer.maddpg import MADDPGAgentTrainer
import tf_slim as layers
import psutil
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pickle
import numpy as np
import time
import os

tf.disable_v2_behavior()

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARRIVAL_PATH = REPO_ROOT / 'data' / 'processed' / 'arrival_100bins.csv'
DEFAULT_POLICY_DIR = REPO_ROOT / 'artifacts' / 'policy'
DEFAULT_RESULTS_DIR = REPO_ROOT / 'results' / 'data'

episode_latencies = [0.0]  # 记录当前 episode 的延迟总和
final_ep_latencies = []  # 记录每个周期的平均延迟，用于绘图


def parse_args():
    parser = argparse.ArgumentParser("Reinforcement Learning experiments for multiagent environments")
    # Environment reset_world
    parser.add_argument("--scenario", type=str, default="simple_reference", help="name of the scenario script")
    parser.add_argument("--max-episode-len", type=int, default=25, help="maximum episode length")
    parser.add_argument("--num-episodes", type=int, default=8000, help="number of episodes")
    parser.add_argument("--num-adversaries", type=int, default=0, help="number of adversaries")
    parser.add_argument("--good-policy", type=str, default="maddpg", help="policy for good agents")
    parser.add_argument("--adv-policy", type=str, default="maddpg", help="policy of adversaries")
    # Core training parameters
    # --- 新增/修改点：参数化 Epsilon ---
    parser.add_argument("--epsilon", type=float, default=0.5, help="initial exploration noise rate")
    parser.add_argument("--min-epsilon", type=float, default=0.05, help="minimum epsilon to keep exploring")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate for Adam optimizer")
    parser.add_argument("--gamma", type=float, default=0.97, help="dis0count factor")
    parser.add_argument("--batch-size", type=int, default=2048, help="number of episodes to optimize at the same time")
    parser.add_argument("--num-units", type=int, default=256, help="number of units in the mlp")
    # Checkpointing
    parser.add_argument("--exp-name", type=str, default="MADDPG", help="name of the experiment")
    parser.add_argument("--save-dir", type=str, default=str(DEFAULT_POLICY_DIR),
                        help="directory in which training state and model should be saved")
    parser.add_argument("--save-rate", type=int, default=100,
                        help="save model once every time this many episodes are completed")
    parser.add_argument("--load-dir", type=str, default="",
                        help="directory in which training state and model are loaded")
    # Evaluation
    parser.add_argument("--restore", action="store_true", default=False)
    parser.add_argument("--display", action="store_true", default=False)
    parser.add_argument("--benchmark", action="store_true", default=False)
    parser.add_argument("--benchmark-iters", type=int, default=10000, help="number of iterations run for benchmarking")
    parser.add_argument("--benchmark-dir", type=str, default="./benchmark_files/",
                        help="directory where benchmark data is saved")
    parser.add_argument("--plots-dir", type=str, default=str(DEFAULT_RESULTS_DIR) + os.sep,
                        help="directory where plot data is saved")
    parser.add_argument("--mode", type=str, default="pure", help="pure,forecast,full")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    return parser.parse_args()


# ==========================================================
# 1. 自动化分析与科研绘图系统 (分为图 A 和 图 B)
# ==========================================================
def set_academic_style():
    """统一设置超大号学术绘图风格"""
    plt.style.use('seaborn-v0_8-paper')
    # 强制全局使用新罗马字体
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 26,  # 子图标题 - 显著放大
        "axes.labelsize": 24,  # 坐标轴标签 (Reward, D1等) - 显著放大
        "xtick.labelsize": 20,  # x轴刻度数字
        "ytick.labelsize": 20,  # y轴刻度数字
        "legend.fontsize": 20,  # 图例文字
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


def plot_full_system_performance(plots_dir, exp_name):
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


# ==========================================================
# 2. 基础组件 (Logger, MLP, Prophet)
# ==========================================================

class Logger(object):
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self): pass


def start_logging(mode):
    log_filename = f"{mode}_log.txt"
    sys.stdout = Logger(log_filename)
    print(f"日志系统已启动，正在记录到 {log_filename}")


def get_mc_forecast_data(file_path=None,
                         periods=144, freq='10T'):
    """
    改进后的预测与资源预置函数
    :param file_path: 数据路径
    :param periods: 预测时长（如果是10T，144代表1天）
    :param freq: 时间频率
    :return: f_lambda (预测需求列表), provisioning (最优资源预置列表)
    """
    warnings.filterwarnings("ignore")
    if file_path is None:
        file_path = DEFAULT_ARRIVAL_PATH

    # 1. 读取数据
    df_orig = pd.read_csv(file_path, skiprows=1, header=None)
    df_orig.columns = ['timestamp', 'y']

    # 2. 预处理：转换时间戳 + 重采样
    df = df_orig.copy()
    df['ds'] = pd.to_datetime(df['timestamp'], unit='s', origin='2018-01-01 00:00:00')
    df = df[['ds', 'y']]

    # 关键改进：处理不规则数据，转换为规则的时间序列
    df.set_index('ds', inplace=True)
    df = df.resample(freq).mean().interpolate(method='linear').reset_index()

    # 归一化（记录均值标准差以便还原）
    mean, std = df['y'].mean(), df['y'].std()
    df['y'] = (df['y'] - mean) / std

    # 3. Prophet 预测：开启周期性
    m = Prophet(
        daily_seasonality=True,
        weekly_seasonality=False,
        yearly_seasonality=False,
        changepoint_prior_scale=0.05
    )
    m.fit(df)

    future = m.make_future_dataframe(periods=periods, freq=freq)
    forecast = m.predict(future)

    # 反归一化并截取预测段
    forecast['yhat_original'] = (forecast['yhat'] * std + mean).clip(lower=0.1)
    test_forecast = forecast.tail(periods)
    f_lambda = test_forecast['yhat_original'].tolist()

    # 4. 蒙特卡洛决策模拟
    provisioning = []
    a, b = 10, 300  # 成本与收益
    n_samples = 2000

    for lamb in f_lambda:
        # 搜索范围：在预测值附近搜索
        u_candidates = np.arange(max(1, int(lamb * 0.5)), int(lamb * 2.5) + 10)

        # 关键改进：向量化采样计算（提升效率）
        d_samples = np.random.poisson(lamb, n_samples)

        best_u = u_candidates[0]
        max_p = -float('inf')

        for u in u_candidates:
            # 利润 = 收益 * min(资源, 需求) - 成本 * 资源
            profits = b * np.minimum(u, d_samples) - a * u
            avg_p = np.mean(profits)

            if avg_p > max_p:
                max_p, best_u = avg_p, u
            else:
                break  # 利润函数为凹函数，开始下降即可停止

        provisioning.append(best_u)

    return f_lambda, provisioning


def plot_curves(rewards, d1_values, arglist):
    """绘制奖励曲线和 D1 目标曲线"""
    import matplotlib.pyplot as plt

    epochs = range(len(d1_values))

    plt.figure(figsize=(12, 5))

    # 子图 1: Mean Reward
    plt.subplot(1, 2, 1)
    plt.plot(rewards, color='blue', label='Mean Reward')
    plt.title('Learning Curve - Reward')
    plt.xlabel('Period (save_rate)')
    plt.ylabel('Reward')
    plt.grid(True)

    # 子图 2: D1 Objective
    plt.subplot(1, 2, 2)
    plt.plot(d1_values, color='red', label='D1 Objective')
    plt.title('System Objective (D1)')
    plt.xlabel('Period (save_rate)')
    plt.ylabel('D1 Value')
    plt.yscale('log')  # 建议用对数坐标，因为 D1 变化范围可能很大
    plt.grid(True, which="both", ls="-")

    plt.tight_layout()
    plt.savefig(str(arglist.plots_dir) + 'training_result.png')
    print(f"图表已保存至: {arglist.plots_dir}training_result.png")
    plt.show()


def mlp_model(input, num_outputs, scope, reuse=False, num_units=256, rnn_cell=None):
    with tf.variable_scope(scope, reuse=reuse):
        out = input
        # 增加一层隐藏层，并确保使用传入的 num_units
        out = layers.fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)
        out = layers.fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)
        out = layers.fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)  # 增加深度
        out = layers.fully_connected(out, num_outputs=num_outputs, activation_fn=None)
        return out


def make_env(scenario_name, arglist, benchmark=False):
    from multiagent.environment import MultiAgentEnv
    import multiagent.scenarios as scenarios

    # load scenario from script
    scenario = scenarios.load(scenario_name + ".py").Scenario()
    # create world
    world = scenario.make_world()
    # create multiagent environment
    if benchmark:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.benchmark_data,
                            info_callback=scenario.info)
    else:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation,
                            info_callback=scenario.info)
    return env


def get_trainers(env, num_adversaries, obs_shape_n, arglist):
    """
    修改为支持 SADDPG (Independent DDPG)
    只需将 local_q_func 设为 True 即可切断 Critic 之间的全局通信
    """
    trainers = []
    model = mlp_model
    trainer = MADDPGAgentTrainer

    # 获取用户指定的策略（可以通过 arglist 动态控制，这里默认使用设定的好/坏策略）
    for i in range(num_adversaries):
        # 假设作为对手也使用 SADDPG
        trainers.append(trainer(
            "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
            local_q_func=True))  # <--- 关键点：True 代表 SADDPG

    for i in range(num_adversaries, env.n):
        trainers.append(trainer(
            "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
            local_q_func=True))  # <--- 关键点：True 代表 SADDPG

    return trainers


# ==========================================================
# 3. 训练主循环
# ==========================================================

def train(arglist, forecast_lambda, mc_provisioning):
    tf.reset_default_graph()
    np.random.seed(arglist.seed)
    tf.set_random_seed(arglist.seed)
    start_logging(arglist.mode)
    process = psutil.Process(os.getpid())
    t_train_start = time.time()

    loss_history = []
    # 指标历史记录
    final_ep_rewards = []
    final_d1_history = []
    final_lat_history = []
    final_mem_history = []
    final_comm_history = []
    final_time_history = []

    # 周期缓冲区
    period_max_latencies = []
    period_d1_values = []
    period_memories = []
    period_comms = []
    period_times = []

    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    # 最佳模型记录变量
    best_mean_reward = -float('inf')
    best_avg_lat = float('inf')

    with U.single_threaded_session():
        print("entering function train")
        # 环境初始化
        from multiagent.environment import MultiAgentEnv
        import multiagent.scenarios as scenarios
        scenario = scenarios.load(arglist.scenario + ".py").Scenario()
        world = scenario.make_world()
        # --- 关键修复：在创建 env 之前先初始化属性占位符 ---
        for agent in world.agents:
            agent.d1 = 0.0
            agent.forecast_load = 0.0
            agent.mc_suggested_u = 0.0
        # ----------------------------------------------
        world.no_forecast = (arglist.mode == "pure")
        world.no_mc = (arglist.mode in ["pure", "forecast"])
        # env = make_env(arglist.scenario, arglist, arglist.benchmark)
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.info)
        obs_shape_n = [env.observation_space[i].shape for i in range(env.n)]
        num_adversaries = min(env.n, arglist.num_adversaries)
        trainers = get_trainers(env, num_adversaries, obs_shape_n, arglist)

        U.initialize()
        if arglist.load_dir == "":
            arglist.load_dir = arglist.save_dir
        if arglist.display or arglist.restore or arglist.benchmark:
            U.load_state(arglist.load_dir)

        episode_rewards = [0.0]
        agent_rewards = [[0.0] for _ in range(env.n)]
        final_ep_rewards = []
        final_ep_ag_rewards = []

        saver = tf.train.Saver()
        obs_n = env.reset()
        episode_step = 0
        train_step = 0
        t_start = time.time()

        print('Starting iterations...')

        initial_eps = arglist.epsilon
        min_eps = arglist.min_epsilon

        # --- 学习率配置 ---
        # 建议初始值设为 1e-3 (0.001)
        initial_lr = 1e-3
        current_lr = initial_lr

        while True:
            t_episode_start = time.time()  # 记录单个 Episode 的开始时间
            # Epsilon 衰减
            total_training_steps = arglist.num_episodes * arglist.max_episode_len
            epsilon = max(min_eps, initial_eps - (initial_eps - min_eps) * (train_step / total_training_steps))

            # --- 学习率阶梯衰减逻辑 ---
            # Step 50000 约等于 Episode 2000 (假设每个episode 25步)
            # Step 100000 约等于 Episode 4000
            if train_step > 100000:
                current_lr = initial_lr * 0.1  # 降为 1e-4
            # 外部数据注入
            curr_idx = train_step % len(forecast_lambda)
            for agent in env.world.agents:
                agent.d1 = 1.0
                agent.forecast_load = forecast_lambda[curr_idx]
                agent.mc_suggested_u = mc_provisioning[curr_idx] if arglist.mode == "full" else 0.0

            # 1. 获取动作
            action_n = []
            for agent, obs in zip(trainers, obs_n):
                action = agent.action(obs)
                if np.random.rand() < epsilon:
                    action = np.random.randint(0, env.world.agentnumber, size=action.shape)
                action_n.append(action)

            # 专家系统干预 (针对 Proposed 模式)
            if arglist.mode == "full":
                u_expert = mc_provisioning[train_step % len(mc_provisioning)]
                # 这里可以按需恢复 u_expert 的修正逻辑

            # 2. 环境演进
            new_obs_n, rew_n, done_n, info_n = env.step(action_n)

            # 记录数据
            current_info = info_n['n']
            # 新代码：增加对 raw_u 的提取
            latencies = [info['latency'] for info in current_info]
            actual_loads = [info['a_lambda'] for info in current_info]
            raw_u_actions = [info.get('raw_u', 0.0) for info in current_info]  # 对应之前在 scenario 增加的 info 键

            inst_max_lat = np.max(latencies)
            # 如果你的 D1 定义是“单位资源带来的延迟”，这里应该用 raw_u
            inst_total_u = max(np.sum(raw_u_actions), 1e-5)
            inst_d1 = inst_max_lat / inst_total_u

            inst_d1 = inst_max_lat / inst_total_u
            period_max_latencies.append(inst_max_lat)
            period_d1_values.append(inst_d1)

            scaled_rew_n = [r / 10.0 for r in rew_n]

            episode_step += 1
            done = all(done_n)
            terminal = (episode_step >= arglist.max_episode_len)

            # 3. 存储经验
            for i, agent in enumerate(trainers):
                agent.experience(obs_n[i], action_n[i], scaled_rew_n[i], new_obs_n[i], done_n[i], terminal)
            obs_n = new_obs_n

            for i, rew in enumerate(rew_n):
                episode_rewards[-1] += rew
                agent_rewards[i][-1] += rew

            # 4. 训练网络
            if train_step > 10000:  # 预热
                for agent in trainers:
                    agent.preupdate()
                for agent in trainers:
                    # =======================================================
                    # 【核心修正】：必须传入 learning_rate=current_lr
                    # 否则底层的 LR 占位符收不到值，衰减就不会生效！
                    # =======================================================
                    loss = agent.update(trainers, train_step, learning_rate=current_lr)

                    if loss:
                        loss_history.append(loss[0])

            train_step += 1

            # 6. 处理 Episode 结束
            if done or terminal:
                # 记录真正的单周期训练效率
                ep_duration = time.time() - t_episode_start
                period_times.append(ep_duration)

                # 记录当前内存占用
                mem_usage = process.memory_info().rss / 1024 / 1024
                period_memories.append(mem_usage)

                period_comms.append((len(env.agents) * env.world.dim_c * 4) / 1024)
                if len(episode_rewards) % arglist.save_rate == 0:

                    # 计算本周期指标
                    mean_reward = np.mean(episode_rewards[-arglist.save_rate:])
                    mean_lat = np.mean(period_max_latencies)
                    mean_d1 = np.mean(period_d1_values)

                    final_ep_rewards.append(mean_reward)
                    final_d1_history.append(mean_d1)
                    final_lat_history.append(mean_lat)

                    final_mem_history.append(np.mean(period_memories))
                    final_comm_history.append(np.mean(period_comms))
                    final_time_history.append(np.mean(period_times))
                    print(
                        "steps: {}, episodes: {}, mean reward: {:.2f}, D1: {:.6f}, AvgLat: {:.3f}ms, LR: {:.1e}, time: {}".format(
                            train_step,
                            len(episode_rewards),
                            mean_reward,
                            mean_d1 * 1000000,
                            round(mean_lat * 1000, 3),
                            current_lr,  # 打印当前学习率以便观察
                            round(time.time() - t_start)))

                    # 持久化数据
                    metric_map = {
                        'rewards': final_ep_rewards, 'd1': final_d1_history, 'latency': final_lat_history,
                        'memory': final_mem_history, 'comm': final_comm_history, 'time': final_time_history
                    }
                    for key, data in metric_map.items():
                        with open(f"{arglist.plots_dir}{arglist.exp_name}_{arglist.mode}_{key}.pkl", 'wb') as f:
                            pickle.dump(data, f)
                    period_memories, period_comms, period_times = [], [], []
                    # --- 保存最佳模型 (Best Checkpoint) ---
                    if mean_reward > best_mean_reward and len(episode_rewards) > 1000:
                        print(f"*** New Best Model Found! (Reward: {mean_reward:.2f} > {best_mean_reward:.2f}) ***")
                        print(f"*** Saving to {arglist.save_dir}_best/ ***")

                        best_mean_reward = mean_reward
                        best_avg_lat = mean_lat

                        best_dir = os.path.join(os.path.dirname(arglist.save_dir), 'best_model')
                        if not os.path.exists(best_dir):
                            os.makedirs(best_dir)
                        U.save_state(best_dir, saver=saver)

                    # 常规保存
                    U.save_state(arglist.save_dir, saver=saver)

                    # 重置缓存
                    period_max_latencies = []
                    period_d1_values = []

                    # 保存数据
                    with open(str(arglist.plots_dir) + 'loss_data.pkl', 'wb') as f:
                        pickle.dump(loss_history, f)
                    with open(str(arglist.plots_dir) + 'd1_objective_data.pkl', 'wb') as f:
                        pickle.dump(final_d1_history, f)

                if len(episode_rewards) > arglist.num_episodes:
                    rew_file_name = str(arglist.plots_dir) + str(arglist.exp_name) + '_rewards.pkl'
                    with open(rew_file_name, 'wb') as fp:
                        pickle.dump(final_ep_rewards, fp)
                    plot_curves(final_ep_rewards, final_d1_history, arglist)
                    print('...Finished total of {} episodes.'.format(len(episode_rewards)))
                    break

                obs_n = env.reset()
                episode_step = 0
                episode_rewards.append(0)
                for a in agent_rewards:
                    a.append(0)

    # 绘图系统
    plot_triple_comparison(arglist.plots_dir, arglist.exp_name)
    if arglist.mode == 'full':
        plot_full_system_performance(arglist.plots_dir, arglist.exp_name)


def get_mc_provisioning():
    # 基础配置
    warnings.filterwarnings("ignore")
    if file_path is None:
        file_path = DEFAULT_ARRIVAL_PATH
    plt.style.use('fivethirtyeight')
    pd.set_option('display.expand_frame_repr', False)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 1000)

    # 1. 数据读取与清理
    # 建议直接在 read_csv 时跳过第一行
    df_orig = pd.read_csv(DEFAULT_ARRIVAL_PATH, skiprows=1, header=None)
    df_orig.columns = ['timestamp', 'ServiceDemand']

    # 记录原始数据的统计特性，用于后续精确还原
    orig_mean = df_orig['ServiceDemand'].mean()
    orig_std = df_orig['ServiceDemand'].std()

    # 准备 Prophet 格式
    df = df_orig.rename(columns={'timestamp': 'ds', 'ServiceDemand': 'y'})
    df['ds'] = pd.to_datetime(df['ds'], unit='s', origin='2018-01-01 00:00:00')

    # 执行归一化 (Z-Score)
    df['y'] = (df['y'] - orig_mean) / orig_std

    # 2. 预测阶段
    m = Prophet()
    m.fit(df)

    # 预测未来 100 个小时
    future = m.make_future_dataframe(periods=100, freq='H')
    forecast = m.predict(future)

    # 3. 反归一化与数据截取
    # 必须使用与归一化配套的还原公式：y = x * std + mean
    forecast['yhat_original'] = forecast['yhat'] * orig_std + orig_mean

    # 保护措施：确保 lambda 不为负数或 NaN
    forecast['yhat_original'] = forecast['yhat_original'].apply(lambda x: max(0.1, x) if not math.isnan(x) else 1.0)

    # 截取预测部分（假设原始输入是 N 行，我们取最后的预测段）
    # 注意：Prophet 的 forecast 包含历史+未来，这里我们要处理的是未来部分
    test_forecast = forecast.tail(100).copy()

    # 4. 蒙特卡洛决策模拟
    provisioning = []
    a = 10  # 资源单位成本
    b = 300  # 资源单位收益
    n = 2000  # 采样次数

    print("开始计算最优资源预置量...")

    for lamb in test_forecast['yhat_original']:
        lamda_val = int(math.ceil(lamb))
        M1 = -float('inf')  # 初始利润设为负无穷
        best_u = 1

        # 产生服从泊松分布的随机需求样本
        d_samples = np.random.poisson(lamda_val, n)

        # 搜索范围：在均值附近搜索，通常 lambda 的 2 倍足够
        search_limit = max(10, 2 * lamda_val)

        for u in range(1, search_limit):
            # 对应论文公式 (3) 的利润计算
            # 收益项：满足需求的部分
            # 成本项：预置的总成本 + 闲置浪费
            # 这里简化为：利润 = 收益*(min(u, d)) - 成本*u
            # 或者使用你提供的公式逻辑：
            profit = np.mean((b - a) * u * (u <= d_samples) + \
                             ((b - a) * d_samples - a * (u - d_samples)) * (u > d_samples))

            if profit > M1:
                M1 = profit
                best_u = u
            else:
                # 利润函数是凹的，一旦开始下降即可停止
                break

        provisioning.append(best_u)

    # 5. 可视化
    plt.figure(figsize=(12, 6))
    line1, = plt.plot(test_forecast['ds'], test_forecast['yhat_original'],
                      c='blue', linestyle="dotted", label='Predicted Lambda ($\lambda$)')
    line2, = plt.plot(test_forecast['ds'], provisioning,
                      color="lightcoral", linewidth=2.5, label='Optimal Provisioning ($u$)')

    plt.legend(loc='upper left')
    plt.xlabel("Datetime", fontsize=14)
    plt.ylabel("Instance Number", fontsize=14)
    plt.title("Dynamic Resource Provisioning based on Prophet & Monte Carlo", fontsize=16)
    plt.xticks(rotation=20)
    plt.grid(True, alpha=0.3)

    # 1. 自动调整布局，防止标签被遮挡（最常用）
    plt.tight_layout()

    # 2. 如果还是显示不全，可以手动增加底部留白
    # bottom=0.2 表示底部留出 20% 的空间给坐标轴文字
    plt.subplots_adjust(bottom=0.2)

    plt.show()

    plt.show()

    print("处理完成。")
    return provisioning


if __name__ == '__main__':
    args = parse_args()
    f_lambda, mc_u = get_mc_forecast_data()
    train(args, f_lambda, mc_u)