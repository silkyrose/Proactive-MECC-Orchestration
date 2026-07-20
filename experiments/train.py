import argparse
import json
import random
import platform
import numpy as np
import tensorflow.compat.v1 as tf
import time
import pickle
import os
import subprocess

import pandas as pd
from pathlib import Path
from aligned_protocol import (
    PROTOCOL_VERSION,
    build_protocol_inputs,
    load_protocol_inputs,
)


import matplotlib.pyplot as plt
import maddpg.common.tf_util as U
from maddpg.trainer.maddpg import MADDPGAgentTrainer
import tf_slim as layers
import psutil
import sys
import matplotlib.pyplot as plt
import pickle
import numpy as np
import time
import os
# 新增引入 DQN 的 Trainer
from MADQN import MADQNAgentTrainer
from MAPPO import MAPPOAgentTrainer  # 在文件顶部导入

tf.disable_v2_behavior()

episode_latencies = [0.0]  # 记录当前 episode 的延迟总和
final_ep_latencies = []    # 记录每个周期的平均延迟，用于绘图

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
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--batch-size", type=int, default=1024, help="replay minibatch size")
    parser.add_argument("--num-units", type=int, default=64, help="hidden units per MLP layer")
    # Checkpointing
    parser.add_argument("--exp-name", type=str, default="MADDPG", help="name of the experiment")
    parser.add_argument("--save-dir", type=str, default="/tmp/policy/", help="directory in which training state and model should be saved")
    parser.add_argument("--save-rate", type=int, default=100, help="save model once every time this many episodes are completed")
    parser.add_argument("--load-dir", type=str, default="", help="directory in which training state and model are loaded")
    # Evaluation
    parser.add_argument("--restore", action="store_true", default=False)
    parser.add_argument("--display", action="store_true", default=False)
    parser.add_argument("--benchmark", action="store_true", default=False)
    parser.add_argument("--benchmark-iters", type=int, default=10000, help="number of iterations run for benchmarking")
    parser.add_argument("--benchmark-dir", type=str, default="./benchmark_files/", help="directory where benchmark data is saved")
    parser.add_argument("--plots-dir", type=str, default="./learning_curves/", help="directory where plot data is saved")
    parser.add_argument("--mode", type=str, default="pure", help="core mode: pure, forecast, or full")
    parser.add_argument("--disable-reactive-fallback", action="store_true", default=False,
                        help="reviewer-only intervention; keeps the selected core mode unchanged")
    # 添加这一行，用于在外部自动化控制算法切换
    parser.add_argument("--algo", type=str, default="MADDPG", help="MADDPG, MAPPO, PRED_MADDPG, RANDOMOFFLOAD, SADDPG, or MADQN")
    # 在 train.py 的 parse_args 函数中新增：
    parser.add_argument(
        "--scheduler", choices=["SUP", "Random"], default="SUP",
        help=("retained scheduler-interface label; formal aggregate-MARL runs "
              "fix SUP, while task-level scheduling is evaluated separately"))
    parser.add_argument("--seed", type=int, default=11, help="random seed used by Python, NumPy and TensorFlow")
    parser.add_argument("--reward-scale", type=float, default=10.0, help="common reward divisor for every algorithm")
    parser.add_argument("--edge-capacity-ceiling", type=float, default=1500.0)
    parser.add_argument("--cloud-capacity", type=float, default=6000.0)
    parser.add_argument("--ppo-batch-size", type=int, default=2000)
    parser.add_argument("--ppo-clip", type=float, default=0.2)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--ppo-entropy-coef", type=float, default=0.01)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--warmup-steps", type=int, default=10000)
    parser.add_argument("--evaluation-periods", type=int, default=144,
                        help="held-out periods to evaluate; formal runs use 144")
    parser.add_argument("--forecast-input", type=str, default=None,
                        help="path to the released aggregate demand series")
    parser.add_argument("--macro-window", type=int, default=6,
                        help="causal rolling window used for macro demand")
    parser.add_argument("--forecast-lag", type=int, default=24,
                        help="lag order of the frozen ridge AR forecast")
    parser.add_argument("--mc-samples", type=int, default=2000,
                        help="Poisson samples per period in provisioning")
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

    # metrics = [
    #     ('rewards', 'Learning Curve - Reward', 'Average Reward', axes[0]),
    #     ('d1', 'System Objective ($D_1$)', '$D_1$ Value', axes[1]),
    #     ('latency', 'System Latency', 'Latency (ms)', axes[2])
    # ]
    # --- 修改后的 metrics 顺序与命名 ---
    metrics = [
        ('latency', 'System Latency', 'Latency (ms)', axes[0]),  # 物理指标第一位
        ('d1', 'System Objective ($D_1$)', '$D_1$ Value', axes[1]),  # 物理指标第二位
        ('rewards', 'Algorithm Convergence', 'Average Reward', axes[2])  # 训练指标退居第三位，并修改Title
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

        # if 'D1' in title or 'Latency' in title:
        #     ax.set_yscale('log')
        if 'D1' in title:  # 仅保留 D1 的对数坐标，让 Latency 使用线性坐标展现平稳度
            ax.set_yscale('log')

        if ax == axes[0]:
            ax.legend(loc='lower right', frameon=True, edgecolor='black')

    plt.tight_layout()
    # 建议同时保存为 pdf，投稿时用 pdf 格式图片质量最高
    plt.savefig(f"{plots_dir}A_Comparative_Analysis.pdf", format='pdf', bbox_inches='tight')
    plt.savefig(f"{plots_dir}A_Comparative_Analysis.png", dpi=300, bbox_inches='tight')
    print("✅ 图 A：超大号新罗马字体与标记点已就绪。")


def plot_triple_comparison_algos(plots_dir, target_mode='full'):
    """算法指标对比图：在固定模式下对比不同算法"""
    set_academic_style()
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    # 算法对比配置：(实验名称前缀, 图例显示名称, 颜色, 线型, 标记点)
    algorithms = [
        ('MADQN', 'MADQN (Baseline)', '#7F8C8D', '--', 'o'),
        ('SADDPG', 'Independent DDPG (Baseline)', '#E67E22', '-.', 's'),
        ('MADDPG', 'MADDPG (Proposed)', '#2980B9', '-', '^')
    ]

    # --- 修正点 1：指标顺序和命名更新 ---
    metrics = [
        ('latency', 'System Latency', 'Latency (ms)', axes[0]),  # 物理指标第一位
        ('d1', 'System Objective ($D_1$)', '$D_1$ Value', axes[1]),  # 物理指标第二位
        ('rewards', 'Algorithm Convergence', 'Average Reward', axes[2])  # 训练指标退居第三位
    ]

    for met_key, title, ylabel, ax in metrics:
        for exp_prefix, label, color, ls, mk in algorithms:
            # 拼接文件名：例如 MADDPG_full_rewards.pkl
            path = f"{plots_dir}{exp_prefix}_{target_mode}_{met_key}.pkl"

            if os.path.exists(path):
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    x = np.arange(len(data)) * 100
                    smooth_data = pd.Series(data).rolling(window=10, min_periods=1).mean()
                    ax.plot(x, smooth_data, label=label, color=color,
                            linestyle=ls, marker=mk, markevery=15, linewidth=3.5)
            else:
                print(f"Warning: Data file not found -> {path}")

        ax.set_title(title, fontweight='bold', pad=20)
        ax.set_ylabel(ylabel, labelpad=10)
        ax.set_xlabel('Episodes', labelpad=10)
        ax.grid(True, linestyle='--', alpha=0.6)

        # --- 修正点 2：严格限定只有 D1 使用对数坐标 ---
        if 'D1' in title:
            ax.set_yscale('log')

        # --- 修正点 3：图例位置优化，放在右上角防止遮挡底部延迟曲线 ---
        if ax == axes[0]:
            ax.legend(loc='upper right', frameon=True, edgecolor='black')

    plt.tight_layout()
    plt.savefig(f"{plots_dir}Algorithm_Comparison_in_{target_mode}.pdf", format='pdf', bbox_inches='tight')
    plt.savefig(f"{plots_dir}Algorithm_Comparison_in_{target_mode}.png", dpi=300, bbox_inches='tight')
    print(f"✅ 算法对比图已就绪，保存在 {plots_dir} 目录下。")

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
    plt.close()
    print("✅ 图 B：性能对比图已导出为高清晰度 PDF。")

# ==========================================================
# 2. 基础组件 (Logger, MLP, deterministic forecasting)
# ==========================================================

class Logger(object):
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def start_logging(arglist):
    os.makedirs(arglist.plots_dir, exist_ok=True)
    log_filename = os.path.join(arglist.plots_dir, 'run.log')
    sys.stdout = Logger(log_filename)
    print('Logging to %s' % log_filename)


def resolve_forecast_path(file_path=None):
    if file_path:
        resolved = Path(file_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError('forecast input not found: %s' % resolved)
        return resolved

    here = Path(__file__).resolve()
    candidates = []
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / 'data' / 'lambda.csv')
    if len(here.parents) > 1:
        candidates.append(here.parents[1] / 'data' / 'processed' / 'lambda.csv')
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        'released forecast input not found; pass --forecast-input explicitly')


def get_aligned_protocol(file_path=None, periods=288, cache_path=None,
                         lag=24, macro_window=6, mc_samples=2000,
                         edge_capacity_ceiling=1500.0):
    """Load or create the frozen, causal provisioning/execution inputs."""
    if cache_path and os.path.exists(cache_path):
        protocol = load_protocol_inputs(Path(cache_path))
        expected = {
            'causal_macro_window': int(macro_window),
            'target_periods': int(periods),
            'mc_samples': int(mc_samples),
        }
        for key, value in expected.items():
            if protocol.metadata.get(key) != value:
                raise ValueError(
                    'cached protocol mismatch for %s: %r != %r'
                    % (key, protocol.metadata.get(key), value)
                )
        expected_model = 'ridge AR(%d), fixed pre-target fit' % int(lag)
        if protocol.metadata.get('forecast_model') != expected_model:
            raise ValueError('cached protocol forecast model mismatch')
        if not np.isclose(
            float(protocol.metadata.get('edge_capacity_ceiling', np.nan)),
            float(edge_capacity_ceiling),
        ):
            raise ValueError('cached protocol capacity ceiling mismatch')
        return protocol

    protocol = build_protocol_inputs(
        resolve_forecast_path(file_path),
        periods=periods,
        lag=lag,
        macro_window=macro_window,
        mc_samples=mc_samples,
        edge_capacity_ceiling=edge_capacity_ceiling,
    )
    if cache_path:
        protocol.save(Path(cache_path))
    return protocol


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
    plt.close()

def mlp_model(input, num_outputs, scope, reuse=False, num_units=256, rnn_cell=None):
    with tf.variable_scope(scope, reuse=reuse):
        out = input
        # 增加一层隐藏层，并确保使用传入的 num_units
        out = layers.fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)
        out = layers.fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu)
        out = layers.fully_connected(out, num_outputs=num_units, activation_fn=tf.nn.relu) # 增加深度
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
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation, scenario.benchmark_data, info_callback=scenario.info)
    else:
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward, scenario.observation, info_callback=scenario.info)
    return env

# def get_trainers(env, num_adversaries, obs_shape_n, arglist):
#     trainers = []
#     model = mlp_model
#     trainer = MADDPGAgentTrainer
#     for i in range(num_adversaries):
#         trainers.append(trainer(
#             "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
#             local_q_func=(arglist.adv_policy=='ddpg')))
#     for i in range(num_adversaries, env.n):
#         trainers.append(trainer(
#             "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
#             local_q_func=(arglist.good_policy=='ddpg')))
#     return trainers
#

def get_trainers(env, num_adversaries, obs_shape_n, arglist):
    trainers = []
    model = mlp_model

    # 根据传入的参数决定使用哪个算法
    algo = arglist.algo.upper()

    # 👉 修复 1：让 RANDOMOFFLOAD 假装自己是 MADDPG，借用它的壳子
    if algo in ["MADDPG", "PRED_MADDPG", "RANDOMOFFLOAD"]:
        trainer = MADDPGAgentTrainer
        local_q = False
    elif algo == "MAPPO":
        trainer = MAPPOAgentTrainer
        local_q = False
    elif algo == "SADDPG":
        trainer = MADDPGAgentTrainer
        local_q = True
    elif algo == "MADQN":
        trainer = MADQNAgentTrainer
        local_q = True

    for i in range(num_adversaries, env.n):
        # 👉 修复 2：在这里也加上 RANDOMOFFLOAD，保证它能被加入 trainers 列表
        if algo in ["MADDPG", "SADDPG", "MAPPO", "PRED_MADDPG", "RANDOMOFFLOAD"]:
            trainers.append(trainer(
                "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist,
                local_q_func=local_q))
        elif algo == "MADQN":
            trainers.append(trainer(
                "agent_%d" % i, model, obs_shape_n, env.action_space, i, arglist))

    return trainers


# ==========================================================
# 3. 训练主循环
# ==========================================================

def install_period_inputs(world, actual_demand, forecast_demand,
                          forecast_capacity, mc_capacity):
    """Install period-t inputs before reset constructs period-t workflows."""
    world.period_actual_demand = float(actual_demand)
    for agent in world.agents:
        agent.d1 = 0.0
        agent.forecast_load = float(forecast_demand)
        agent.forecast_capacity = float(forecast_capacity)
        agent.mc_suggested_u = float(np.clip(
            mc_capacity, 1.0, world.edge_capacity_ceiling
        ))


def mechanism_metrics(world, selected_actions, executed_actions, info):
    """Return observable effects of feasibility correction and provisioning."""
    selected = np.concatenate([
        np.asarray(action, dtype=np.int32).reshape(-1)
        for action in selected_actions
    ])
    executed = np.concatenate([
        np.asarray(action, dtype=np.int32).reshape(-1)
        for action in executed_actions
    ])
    if selected.shape != executed.shape or len(executed) != len(world.jobs):
        raise ValueError('selected/executed action vectors do not match workflows')

    cloud_id = len(world.agents) - 1
    workload = np.asarray(
        [float(job.instnum) for job in world.jobs], dtype=np.float64
    )
    edge_info = info[:-1]
    return {
        'fallback_ratio': float(np.mean(selected != executed)),
        'cloud_assignment_ratio': float(np.mean(executed == cloud_id)),
        'cloud_workload_ratio': float(
            np.sum(workload[executed == cloud_id]) / max(np.sum(workload), 1e-12)
        ),
        'overload_frequency': float(any(
            item['load'] >= 1.0 for item in edge_info
        )),
        'mean_edge_capacity': float(np.mean([
            item['raw_u'] for item in edge_info
        ])),
        'capacity_cost': float(10.0 * np.sum([
            item['raw_u'] for item in edge_info
        ])),
        'mean_origin_workload': float(
            np.sum(workload) / max(len(world.agents), 1)
        ),
    }


def evaluate_policy(env, scenario, trainers, arglist, actual_values,
                    forecast_values, mc_values, forecast_capacities):
    """Evaluate a frozen policy on held-out provisioning periods."""
    metric_names = [
        'latency', 'd1', 'deadline_miss_ratio', 'tardiness', 'reward',
        'fallback_ratio', 'cloud_assignment_ratio', 'cloud_workload_ratio',
        'overload_frequency', 'mean_edge_capacity', 'capacity_cost',
        'mean_origin_workload',
    ]
    episode_metrics = {name: [] for name in metric_names}
    env.world.workflow_phase = 'eval'
    env.world.workflow_episode_index = 0

    eval_rng = np.random.RandomState(arglist.seed + 100000)
    for period_index in range(len(forecast_values)):
        install_period_inputs(
            env.world,
            actual_values[period_index],
            forecast_values[period_index],
            forecast_capacities[period_index],
            mc_values[period_index],
        )
        observations = env.reset()

        latencies = []
        d1_values = []
        tardiness_values = []
        rewards = []
        mechanism_values = {name: [] for name in metric_names[5:]}
        misses = 0
        deadlines = 0
        for _ in range(arglist.max_episode_len):
            if arglist.algo.upper() == 'RANDOMOFFLOAD':
                actions = [np.asarray(
                    [eval_rng.randint(int(ncat)) for ncat in space.nvec],
                    dtype=np.int32)
                    for space in env.action_space]
            else:
                actions = [np.asarray(trainer.deterministic_action(obs),
                                      dtype=np.int32)
                           for trainer, obs in zip(trainers, observations)]
            observations, reward_n, _, info_n = env.step(actions)
            info = info_n['n']
            step_mechanisms = mechanism_metrics(
                env.world,
                actions,
                info_n.get('executed_action_n', actions),
                info,
            )
            for name, value in step_mechanisms.items():
                mechanism_values[name].append(value)
            max_latency = max(item['latency'] for item in info)
            total_capacity = max(sum(item['raw_u'] for item in info), 1.0)
            latencies.append(max_latency)
            d1_values.append(max_latency / total_capacity)
            tardiness_values.append(np.mean(
                [item['tardiness'] for item in info]))
            rewards.append(float(np.mean(reward_n)))
            misses += sum(item['deadline_misses'] for item in info)
            deadlines += sum(item['deadline_total'] for item in info)

        episode_metrics['latency'].append(float(np.mean(latencies)))
        episode_metrics['d1'].append(float(np.mean(d1_values)))
        episode_metrics['deadline_miss_ratio'].append(
            float(misses / max(deadlines, 1)))
        episode_metrics['tardiness'].append(float(np.mean(tardiness_values)))
        episode_metrics['reward'].append(float(np.sum(rewards)))
        for name, values in mechanism_values.items():
            episode_metrics[name].append(float(np.mean(values)))

    summary = {}
    for name, values in episode_metrics.items():
        array = np.asarray(values, dtype=np.float64)
        period_std = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
        summary[name] = {
            'mean': float(np.mean(array)),
            'period_std': period_std,
            'n_periods': int(len(array)),
        }
    evaluation_arrays = {
        key: np.asarray(value) for key, value in episode_metrics.items()
    }
    evaluation_arrays.update({
        'input_actual_demand': np.asarray(actual_values),
        'input_forecast_demand': np.asarray(forecast_values),
        'input_forecast_capacity': np.asarray(forecast_capacities),
        'input_mc_capacity': np.asarray(mc_values),
    })
    np.savez(os.path.join(arglist.plots_dir, 'evaluation_raw.npz'),
             **evaluation_arrays)
    with open(os.path.join(arglist.plots_dir, 'evaluation_summary.json'),
              'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2)
    return summary

def train(arglist, protocol):

    random.seed(arglist.seed)
    np.random.seed(arglist.seed)
    tf.reset_default_graph()
    tf.set_random_seed(arglist.seed)
    actual_demand = np.asarray(protocol.actual_demand, dtype=np.float64)
    forecast_lambda = np.asarray(protocol.forecast_demand, dtype=np.float64)
    mc_provisioning = np.asarray(protocol.mc_capacity, dtype=np.float64)
    forecast_capacity = np.asarray(
        protocol.forecast_capacity, dtype=np.float64
    )
    split_index = int(protocol.split_index)
    if not (
        len(actual_demand) == len(forecast_lambda) == len(mc_provisioning)
        == len(forecast_capacity)
    ):
        raise ValueError('aligned protocol arrays must have identical lengths')
    if split_index < 1 or split_index >= len(forecast_lambda):
        raise ValueError('aligned protocol must contain train and evaluation periods')
    start_logging(arglist)
    process = psutil.Process(os.getpid())
    t_train_start = time.time()
	
    loss_history = []
    # 指标历史记录
    final_ep_rewards = []
    final_d1_history = []
    final_lat_history = []
    final_tar_history = []
    final_mem_history = []
    final_comm_history = []
    final_time_history = []
    final_fallback_history = []
    final_cloud_assignment_history = []
    final_cloud_workload_history = []
    final_overload_history = []
    final_edge_capacity_history = []
    final_capacity_cost_history = []

    # 周期缓冲区
    period_max_latencies = []
    period_d1_values = []
    period_tardiness = []
    period_memories = []
    period_comms = []
    period_times = []
    period_fallback_ratios = []
    period_cloud_assignment_ratios = []
    period_cloud_workload_ratios = []
    period_overload_frequencies = []
    period_edge_capacities = []
    period_capacity_costs = []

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
        if arglist.mode not in ["pure", "forecast", "full"]:
            raise ValueError("mode must be one of pure, forecast, or full")
        # Keep the three original modes unchanged. The named PRED_MADDPG
        # baseline sees the forecast feature while retaining pure-mode fixed
        # capacity and no Monte Carlo provisioning.
        world.no_forecast = (arglist.mode == "pure" and
                             arglist.algo.upper() != "PRED_MADDPG")
        world.no_mc = (arglist.mode in ["pure", "forecast"])
        world.provisioning_policy = {
            "pure": "fixed",
            "forecast": "forecast", "full": "mc"
        }[arglist.mode]
        world.cloud_fallback = not arglist.disable_reactive_fallback
        world.scheduler_type = getattr(arglist, 'scheduler', 'SUP')
        world.edge_capacity_ceiling = float(arglist.edge_capacity_ceiling)
        world.cloud_capacity = float(arglist.cloud_capacity)
        world.fixed_edge_capacity = float(protocol.fixed_capacity)
        world.workflow_seed = int(arglist.seed)
        training_periods = split_index
        world.workflow_phase = 'train'
        world.workflow_episode_index = 0
        install_period_inputs(
            world,
            actual_demand[0],
            forecast_lambda[0],
            forecast_capacity[0],
            mc_provisioning[0],
        )
        scenario.reset_world(world)
        env = MultiAgentEnv(world, scenario.reset_world, scenario.reward,
                            scenario.observation, scenario.info)
        print('Run configuration: algo=%s mode=%s seed=%d action=5x6 '
              'forecast_visible=%s mc_capacity=%s reactive_fallback=%s '
              'edge_ceiling=%.1f fixed_mean=%.3f cloud=%.1f' %
              (arglist.algo, arglist.mode, arglist.seed,
               not world.no_forecast, not world.no_mc,
               world.cloud_fallback, world.edge_capacity_ceiling,
               world.fixed_edge_capacity, world.cloud_capacity))
        # --- 修改修复：完全信任底层环境的观测维度，不再人工加 1 ---
        obs_shape_n = []
        for i in range(env.n):
            base_dim = env.observation_space[i].shape[0]
            obs_shape_n.append((base_dim,))
        # -----------------------------------------------------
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
        obs_n = [scenario.observation(agent, world)
                 for agent in env.world.agents]
        episode_step = 0
        train_step = 0
        t_start = time.time()

        print('Starting iterations...')

        initial_eps = arglist.epsilon
        min_eps = arglist.min_epsilon

        # --- 学习率配置 ---
        initial_lr = arglist.lr
        current_lr = initial_lr
        # 👉 新增：为第一步提供一个合理的 D1 初始值
        inst_d1 = 1.0

        # === 🌟 核心修改 1：初始化事件触发器锚点 ===
        last_updated_mc_u = mc_provisioning[0]
        last_lambda_anchor = forecast_lambda[0]
        DRIFT_THRESHOLD = 0.20  # 状态漂移容忍度设为 20% (可微调)
        trigger_count = 0
        # =================================================


        while True:
            t_episode_start = time.time() # 记录单个 Episode 的开始时间
            # Epsilon 衰减
            total_training_steps = arglist.num_episodes * arglist.max_episode_len
            epsilon = max(min_eps, initial_eps - (initial_eps - min_eps) * (train_step / total_training_steps))


            # Proposed 算法及其他基线：保持最初完美的快速收敛节奏
            if train_step > 100000:
                current_lr = initial_lr * 0.01  # 降为 1e-5 (最终打磨)
            elif train_step > 50000:
                current_lr = initial_lr * 0.1  # 降为 1e-4 (锁住权重)
            else:
                current_lr = initial_lr  # 保持 1e-3

            # ==========================================================
            # 🌟 修复 1：提取当前 Episode 的宏观索引 (全局可用)
            # ==========================================================
            curr_ep_idx = (len(episode_rewards) - 1) % training_periods

            # 仅在每个 Episode 的第 1 步更新环境的先验数据，并在接下来的 25 步内严格锁死
            if episode_step == 0:
                stable_pred_lambda = forecast_lambda[curr_ep_idx]
                stable_mc_u = mc_provisioning[curr_ep_idx]
                stable_forecast_u = forecast_capacity[curr_ep_idx]
                install_period_inputs(
                    world,
                    actual_demand[curr_ep_idx],
                    stable_pred_lambda,
                    stable_forecast_u,
                    stable_mc_u,
                )
                # Refresh observations after installing period-level inputs.
                obs_n = [scenario.observation(item, world)
                         for item in env.world.agents]
            # ==========================================================
            # 1. 直接使用底层传来的干净状态 (Current State)
            modified_obs_n = obs_n

            # 2. 获取动作 (必须喂入 modified_obs_n)
            action_n = []
            algo_name = arglist.algo.upper()
            for i, (agent, obs) in enumerate(zip(trainers, modified_obs_n)):
                if algo_name == "RANDOMOFFLOAD":
                    action = np.asarray(
                        env.action_space[i].sample(), dtype=np.int32)
                else:
                    action = np.asarray(agent.action(obs), dtype=np.int32)
                    # MAPPO already samples its categorical policy; external
                    # epsilon would invalidate the behavior-policy likelihood.
                    if algo_name != "MAPPO" and np.random.rand() < epsilon:
                        action = np.asarray(
                            env.action_space[i].sample(), dtype=np.int32)
                action_n.append(action)

            # 专家系统干预 (针对 Proposed 模式)
            if arglist.mode == "full":
                # 👉 修复 3：同样使用宏观周期索引
                u_expert = mc_provisioning[curr_ep_idx]

            # 3. 环境演进获取新状态 (Next State)
            new_obs_n, rew_n, done_n, info_n = env.step(action_n)

            # 【修复】：直接信任底层吐出的新状态，消除双重拼接导致的特征冗余
            modified_new_obs_n = new_obs_n

            # 记录数据等指标...
            current_info = info_n['n']
            step_mechanisms = mechanism_metrics(
                world,
                action_n,
                info_n.get('executed_action_n', action_n),
                current_info,
            )
            period_fallback_ratios.append(
                step_mechanisms['fallback_ratio']
            )
            period_cloud_assignment_ratios.append(
                step_mechanisms['cloud_assignment_ratio']
            )
            period_cloud_workload_ratios.append(
                step_mechanisms['cloud_workload_ratio']
            )
            period_overload_frequencies.append(
                step_mechanisms['overload_frequency']
            )
            period_edge_capacities.append(
                step_mechanisms['mean_edge_capacity']
            )
            period_capacity_costs.append(
                step_mechanisms['capacity_cost']
            )
            latencies = [info['latency'] for info in current_info]
            actual_loads = [info['a_lambda'] for info in current_info]
            raw_u_actions = [info.get('raw_u', 0.0) for info in current_info]
            # === 【新增】：提取当前步骤的平均逾期惩罚 ===
            step_tardiness = np.mean([info.get('tardiness', 0.0) for info in current_info])
            period_tardiness.append(step_tardiness)
            # ==========================================
            inst_max_lat = np.max(latencies)
            inst_total_u = max(np.sum(raw_u_actions), 1e-5)
            inst_d1 = inst_max_lat / inst_total_u

            period_max_latencies.append(inst_max_lat)
            period_d1_values.append(inst_d1)

            scaled_rew_n = [r / arglist.reward_scale for r in rew_n]

            episode_step += 1
            done = all(done_n)
            terminal = (episode_step >= arglist.max_episode_len)

            # MADDPG critics consume the corrected executed destinations. MAPPO
            # must retain the policy-sampled action for a valid PPO likelihood;
            # the external correction remains part of the environment transition.
            executed_action_n = info_n.get('executed_action_n', action_n)
            replay_action_n = (action_n if algo_name == 'MAPPO'
                               else executed_action_n)
            for i, agent in enumerate(trainers):
                agent.experience(modified_obs_n[i], replay_action_n[i],
                                 scaled_rew_n[i], modified_new_obs_n[i],
                                 done_n[i], terminal)

            # 推进状态以备下一次循环
            obs_n = new_obs_n
            # ==========================================================

            for i, rew in enumerate(rew_n):
                episode_rewards[-1] += rew
                agent_rewards[i][-1] += rew

            algo_name = arglist.algo.upper()

            # 4. 训练网络
            if train_step > arglist.warmup_steps or algo_name == "MAPPO":  # 预热
                for agent in trainers:
                    agent.preupdate()
                for agent in trainers:
                    loss = None
                    # =======================================================
                    # 算法更新路由：将 MADDPG 体系与 MAPPO 彻底隔离
                    # =======================================================
                    algo_name = arglist.algo.upper()

                    if algo_name in ["MADDPG", "PRED_MADDPG", "SADDPG", "MADQN"]:
                        # 尝试为你的 Proposedaction = agent.actionaction = agent.action 架构保留动态学习率衰减的优势
                        try:
                            loss = agent.update(trainers, train_step, learning_rate=current_lr)
                        except TypeError:
                            # 兼容性保护：如果你的 MADDPG 底层其实也没写这个接口，自动回退
                            loss = agent.update(trainers, train_step)

                    elif algo_name == "MAPPO":
                        # MAPPO 专用的独立更新接口 (自带内部 PPO 多 Epoch 逻辑，不接收 LR 传参)
                        loss = agent.update(trainers, train_step)
                    elif algo_name == "RANDOMOFFLOAD":
                        pass  # 纯随机卸载，无需训练网络，直接跳过节约算力！
                    else:
                        # 兜底逻辑
                        loss = agent.update(trainers, train_step)

                    if loss is not None:
                        loss_values = np.asarray(loss, dtype=np.float64).reshape(-1)
                        if not np.all(np.isfinite(loss_values)):
                            raise FloatingPointError(
                                'non-finite %s loss at training step %d: %r'
                                % (algo_name, train_step, loss)
                            )
                        loss_history.append(float(loss_values[0]))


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
                    mean_tar = np.mean(period_tardiness)  # <--- 【新增】

                    final_ep_rewards.append(mean_reward)
                    final_d1_history.append(mean_d1)
                    final_lat_history.append(mean_lat)
                    final_tar_history.append(mean_tar)  # <--- 【新增】

                    final_mem_history.append(np.mean(period_memories))
                    final_comm_history.append(np.mean(period_comms))
                    final_time_history.append(np.mean(period_times))
                    final_fallback_history.append(
                        np.mean(period_fallback_ratios)
                    )
                    final_cloud_assignment_history.append(
                        np.mean(period_cloud_assignment_ratios)
                    )
                    final_cloud_workload_history.append(
                        np.mean(period_cloud_workload_ratios)
                    )
                    final_overload_history.append(
                        np.mean(period_overload_frequencies)
                    )
                    final_edge_capacity_history.append(
                        np.mean(period_edge_capacities)
                    )
                    final_capacity_cost_history.append(
                        np.mean(period_capacity_costs)
                    )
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
                        'tardiness': final_tar_history,  # <--- 【新增】将其加入保存字典
                        'memory': final_mem_history, 'comm': final_comm_history, 'time': final_time_history,
                        'fallback_ratio': final_fallback_history,
                        'cloud_assignment_ratio': final_cloud_assignment_history,
                        'cloud_workload_ratio': final_cloud_workload_history,
                        'overload_frequency': final_overload_history,
                        'mean_edge_capacity': final_edge_capacity_history,
                        'capacity_cost': final_capacity_cost_history,
                    }
                    for key, data in metric_map.items():
                        with open(f"{arglist.plots_dir}{arglist.exp_name}_{arglist.mode}_{key}.pkl", 'wb') as f:
                            pickle.dump(data, f)
                    period_memories, period_comms, period_times = [], [], []
                    # --- 保存最佳模型 (Best Checkpoint) ---
                    # 👈 回退：用最原始的判断，不设门槛，只要 Reward 创新高就存！
                    # --- 保存最佳模型 (Best Checkpoint) ---
                    # 恢复你最初的完美设定：经过 1000 个 Episode 的充分磨合后，才开始保存！
                    # --- 完美的静默追踪保存策略 ---
                    # 第一层逻辑：只要打破历史最高分，系统就在后台默默更新记录（从 Episode 1 开始就生效）
                    if mean_reward > best_mean_reward:
                        best_mean_reward = mean_reward
                        best_avg_lat = mean_lat

                        # 第二层逻辑：虽然分数破纪录了，但必须看资历。度过预热期（>1000），才真正写进硬盘！
                        if len(episode_rewards) > 1000:
                            print(f"*** New Best Model Found and Saved! (Reward: {mean_reward:.2f}) ***")
                            print(f"*** Saving to {arglist.save_dir}_best/ ***")

                            best_dir = os.path.join(os.path.dirname(arglist.save_dir), 'best_model')
                            if not os.path.exists(best_dir):
                                os.makedirs(best_dir)
                            U.save_state(best_dir, saver=saver)

                    # 常规保存
                    U.save_state(arglist.save_dir, saver=saver)

                    # 重置缓存
                    period_max_latencies = []
                    period_d1_values = []
                    period_tardiness = []  # <--- 【新增重置】
                    period_fallback_ratios = []
                    period_cloud_assignment_ratios = []
                    period_cloud_workload_ratios = []
                    period_overload_frequencies = []
                    period_edge_capacities = []
                    period_capacity_costs = []

                    # 保存数据
                    with open(str(arglist.plots_dir) + 'loss_data.pkl', 'wb') as f:
                        pickle.dump(loss_history, f)
                    with open(str(arglist.plots_dir) + 'd1_objective_data.pkl', 'wb') as f:
                        pickle.dump(final_d1_history, f)

                if len(episode_rewards) >= arglist.num_episodes:
                    rew_file_name = str(arglist.plots_dir) + str(arglist.exp_name) + '_rewards.pkl'
                    with open(rew_file_name, 'wb') as fp:
                        pickle.dump(final_ep_rewards, fp)
                    held_out_end = min(
                        len(forecast_lambda),
                        split_index + int(arglist.evaluation_periods),
                    )
                    if held_out_end <= split_index:
                        raise ValueError('evaluation_periods must be positive')
                    evaluation = evaluate_policy(
                        env, scenario, trainers, arglist,
                        np.asarray(actual_demand[split_index:held_out_end]),
                        np.asarray(forecast_lambda[split_index:held_out_end]),
                        np.asarray(mc_provisioning[split_index:held_out_end]),
                        np.asarray(forecast_capacity[split_index:held_out_end]))
                    print('Held-out evaluation: %s' % json.dumps(evaluation))
                    plot_curves(final_ep_rewards, final_d1_history, arglist)
                    print('...Finished total of {} episodes.'.format(len(episode_rewards)))
                    break

                next_ep_idx = len(episode_rewards) % training_periods
                install_period_inputs(
                    world,
                    actual_demand[next_ep_idx],
                    forecast_lambda[next_ep_idx],
                    forecast_capacity[next_ep_idx],
                    mc_provisioning[next_ep_idx],
                )
                obs_n = env.reset()
                episode_step = 0
                episode_rewards.append(0)
                for a in agent_rewards:
                    a.append(0)

    # # 绘图系统
    # plot_triple_comparison(arglist.plots_dir, arglist.exp_name)
    # if arglist.mode == 'full':
    #     plot_full_system_performance(arglist.plots_dir, arglist.exp_name)
    # --- 修改为 ---
    print(f"[{arglist.algo}] 在 {arglist.mode} 模式下的训练与数据保存已完成。")

if __name__ == '__main__':
    args = parse_args()
    repository_root = Path(__file__).resolve().parents[1]
    try:
        git_commit_sha = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=str(repository_root),
            text=True,
        ).strip()
        git_worktree_dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], cwd=str(repository_root),
            text=True,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        git_commit_sha = 'unavailable'
        git_worktree_dirty = None
    results_root = os.path.abspath(args.plots_dir)
    experiment_root = os.path.join(results_root, args.exp_name)
    intervention_suffix = '_no_fallback' if args.disable_reactive_fallback else ''
    run_name = '%s_%s%s_seed_%d' % (
        args.algo.lower(), args.mode, intervention_suffix, args.seed)
    run_dir = os.path.join(experiment_root, run_name)
    os.makedirs(run_dir, exist_ok=True)
    args.plots_dir = run_dir + os.sep
    args.save_dir = os.path.join(run_dir, 'checkpoints')

    cache_path = os.path.join(experiment_root, 'provisioning_inputs.npz')
    protocol = get_aligned_protocol(
        file_path=args.forecast_input,
        periods=288,
        cache_path=cache_path,
        lag=args.forecast_lag,
        macro_window=args.macro_window,
        mc_samples=args.mc_samples,
        edge_capacity_ceiling=args.edge_capacity_ceiling,
    )
    with open(os.path.join(experiment_root, 'protocol_metadata.json'),
              'w', encoding='utf-8') as stream:
        json.dump(protocol.metadata, stream, indent=2, ensure_ascii=False)
    tensorflow_gpus = tf.config.list_physical_devices('GPU')
    tensorflow_gpu_details = []
    for gpu in tensorflow_gpus:
        details = tf.config.experimental.get_device_details(gpu)
        tensorflow_gpu_details.append({
            'physical_device': gpu.name,
            'device_name': details.get('device_name', ''),
            'compute_capability': details.get('compute_capability'),
        })
    manifest = vars(args).copy()
    manifest.update({
        'action_encoding': '5 workflow destinations x 6 categorical choices',
        'protocol_version': PROTOCOL_VERSION,
        'git_commit_sha': git_commit_sha,
        'git_worktree_dirty': git_worktree_dirty,
        'protocol_metadata': protocol.metadata,
        'provisioning_cache': cache_path,
        'forecast_input': str(resolve_forecast_path(args.forecast_input)),
        'forecast_periods': len(protocol.forecast_demand),
        'fixed_edge_capacity': float(protocol.fixed_capacity),
        'training_steps': args.num_episodes * args.max_episode_len,
        'learner_reward_divisor': args.reward_scale,
        'reported_reward': 'unscaled environment reward',
        'python_version': platform.python_version(),
        'tensorflow_version': tf.__version__,
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
        'platform': platform.platform(),
        'visible_tensorflow_gpus': [item.name for item in tensorflow_gpus],
        'tensorflow_gpu_details': tensorflow_gpu_details,
        'tf_force_gpu_allow_growth': os.environ.get('TF_FORCE_GPU_ALLOW_GROWTH'),
        'tf_deterministic_ops': os.environ.get('TF_DETERMINISTIC_OPS'),
        'train_periods': int(protocol.split_index),
        'held_out_evaluation_periods': int(min(
            args.evaluation_periods,
            len(protocol.forecast_demand) - protocol.split_index,
        )),
        'workflow_train_records': 'MAjobinput rows 0-7999',
        'workflow_evaluation_records': 'MAjobinput rows 8000-9999',
        'workflow_records_per_episode': 30,
        'instance_winsorization': 'training-record 99th percentile',
        'instance_scale': 0.25,
        'information_profile': (
            'forecast_feature_with_fixed_capacity_no_mc'
            if args.algo.upper() == 'PRED_MADDPG' and args.mode == 'pure'
            else args.mode),
        'scheduler_scope': (
            'interface label in aggregate MARL; task-level DAG scheduling is '
            'evaluated by the separate scheduling benchmark'),
        'control_type': ('evaluation_only' if args.algo.upper() in
                         ['RANDOMOFFLOAD'] else 'learned'),
    })
    with open(os.path.join(run_dir, 'manifest.json'), 'w', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    train(args, protocol)
    with open(os.path.join(run_dir, 'COMPLETED.json'), 'w',
              encoding='utf-8') as stream:
        json.dump({'status': 'complete', 'seed': args.seed,
                   'algo': args.algo, 'mode': args.mode,
                   'protocol_version': PROTOCOL_VERSION},
                  stream, indent=2)
