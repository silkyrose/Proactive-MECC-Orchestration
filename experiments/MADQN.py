import numpy as np
import random
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
import maddpg.common.tf_util as U

from maddpg.common.distributions import make_pdtype
from maddpg import AgentTrainer
from maddpg.trainer.replay_buffer import ReplayBuffer


def make_update_exp(vals, target_vals):
    polyak = 1.0 - 1e-2
    expression = []
    for var, var_target in zip(sorted(vals, key=lambda v: v.name), sorted(target_vals, key=lambda v: v.name)):
        expression.append(var_target.assign(polyak * var_target + (1.0 - polyak) * var))
    expression = tf.group(*expression)
    return U.function([], [], updates=[expression])


def q_train_dqn(make_obs_ph_n, act_space_n, q_index, q_func, optimizer, grad_norm_clipping=None, scope="trainer",
                reuse=None, num_units=256, lr_ph=None):
    with tf.variable_scope(scope, reuse=reuse):
        act_pdtype_n = [make_pdtype(act_space) for act_space in act_space_n]
        obs_ph_n = make_obs_ph_n
        act_ph_n = [act_pdtype_n[i].sample_placeholder([None], name="action" + str(i)) for i in range(len(act_space_n))]
        target_ph = tf.placeholder(tf.float32, [None], name="target")

        # 对于 MADQN (独立 DQN)，只使用本地的 observation
        q_input = obs_ph_n[q_index]

        # 🌟 核心修复 1：提前转换数据类型
        current_act = tf.cast(act_ph_n[q_index], tf.float32)

        # 🌟 核心修复 2：放弃会导致维度爆炸(85)的 param_shape，严格对齐真实动作的维度(6)
        action_dim = int(current_act.shape[1])

        # Q Network (输出对应动作维度的 Q 值)
        q_values = q_func(q_input, action_dim, scope="q_func", num_units=num_units)
        q_func_vars = U.scope_vars(U.absolute_scope_name("q_func"))

        # Target Network
        target_q_values = q_func(q_input, action_dim, scope="target_q_func", num_units=num_units)
        target_q_func_vars = U.scope_vars(U.absolute_scope_name("target_q_func"))

        # 动作选择机制 (获取真实采取动作的 Q 值)
        # 将 MultiDiscrete 的 one-hot 动作乘以 Q 值得到所选动作的 Q
        # 🌟 修复: 强制将动作占位符转换为 float32
        current_act = tf.cast(act_ph_n[q_index], tf.float32)
        q_selected = tf.reduce_sum(q_values * current_act, axis=1)

        # 损失计算: MSE(Q_target - Q_selected)
        q_loss = tf.reduce_mean(tf.square(q_selected - target_ph))

        optimize_expr = U.minimize_and_clip(optimizer, q_loss, q_func_vars, grad_norm_clipping)

        inputs = obs_ph_n + act_ph_n + [target_ph]
        if lr_ph is not None:
            inputs.append(lr_ph)

        train = U.function(inputs=inputs, outputs=q_loss, updates=[optimize_expr])
        update_target_q = make_update_exp(q_func_vars, target_q_func_vars)

        # 动作评估节点
        eval_q = U.function(inputs=[q_input], outputs=q_values)
        eval_target_q = U.function(inputs=[q_input], outputs=target_q_values)

        return train, update_target_q, {'eval_q': eval_q, 'eval_target_q': eval_target_q}


class MADQNAgentTrainer(AgentTrainer):
    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args):
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.act_space_n = act_space_n

        obs_ph_n = []
        for i in range(self.n):
            obs_ph_n.append(U.BatchInput(obs_shape_n[i], name="observation" + str(i)).get())

        self.lr_ph = tf.placeholder(tf.float32, shape=[], name="learning_rate")
        optimizer = tf.train.AdamOptimizer(learning_rate=self.lr_ph)

        # 初始化 DQN
        self.q_train, self.q_update, self.q_debug = q_train_dqn(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            q_index=agent_index,
            q_func=model,
            optimizer=optimizer,
            grad_norm_clipping=0.5,
            num_units=args.num_units,
            lr_ph=self.lr_ph
        )

        self.replay_buffer = ReplayBuffer(1e6)
        self.max_replay_buffer_len = args.batch_size * args.max_episode_len
        self.replay_sample_index = None

    def action(self, obs):
        """
        动作选择：直接返回 Q 网络输出。
        外层的 train.py 会统一处理 Epsilon-Greedy 探索和动作格式转换。
        """
        q_vals = self.q_debug['eval_q'](obs[None])[0]
        return q_vals

    # def action(self, obs, epsilon=0.05):
    #     """
    #     动作选择：Epsilon-Greedy 策略
    #     针对 MultiDiscrete 空间进行适配
    #     """
    #     if np.random.rand() < epsilon:
    #         # 随机探索
    #         act_pdtype = make_pdtype(self.act_space_n[self.agent_index])
    #         return act_pdtype.sample()
    #     else:
    #         # 贪婪利用
    #         q_vals = self.q_debug['eval_q'](obs[None])[0]
    #         # 根据网络输出构建对应的确定性动作
    #         # 此处简单处理：网络输出本身就是对各动作维度的倾向性，通过 argmax/gumbel 等转换为合法动作
    #         # 在该框架中，可以直接返回 q_vals，外层会有 pdfromflat 处理，或手动转 one-hot
    #         return q_vals

    def experience(self, obs, act, rew, new_obs, done, terminal):
        self.replay_buffer.add(obs, act, rew, new_obs, float(done))

    def preupdate(self):
        self.replay_sample_index = None

    def update(self, agents, t, learning_rate=None):
        if len(self.replay_buffer) < self.max_replay_buffer_len:
            return
        if not t % 100 == 0:
            return

        if learning_rate is None:
            learning_rate = self.args.lr

        self.replay_sample_index = self.replay_buffer.make_index(self.args.batch_size)
        index = self.replay_sample_index

        obs_n, obs_next_n, act_n = [], [], []
        for i in range(self.n):
            obs, act, rew, obs_next, done = agents[i].replay_buffer.sample_index(index)
            obs_n.append(obs)
            obs_next_n.append(obs_next)
            act_n.append(act)
        obs, act, rew, obs_next, done = self.replay_buffer.sample_index(index)

        # 计算 Target Q (基于 Double DQN 或者普通 DQN 逻辑)
        # 取 next_obs 的最大 Target Q 值
        target_q_next_vals = self.q_debug['eval_target_q'](obs_next_n[self.agent_index])

        # 简化处理：对于 MultiDiscrete 空间，近似取各个子维度最大值的和或均值
        # 这里用最大值代表 next state 的整体预期回报
        max_q_next = np.max(target_q_next_vals, axis=1)
        target_q = rew + self.args.gamma * (1.0 - done) * max_q_next

        # 训练网络
        q_loss = self.q_train(*(obs_n + act_n + [target_q, learning_rate]))

        # 软更新目标网络
        self.q_update()

        return [q_loss, q_loss, np.mean(target_q), np.mean(rew), np.mean(max_q_next), np.std(target_q)]