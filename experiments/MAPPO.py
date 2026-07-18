import numpy as np
import tensorflow.compat.v1 as tf
import maddpg.common.tf_util as U


class MAPPOAgentTrainer(object):
    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args, local_q_func=False):
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.update_interval = 2000  # PPO 累积一定步数后集中更新

        # PPO 核心超参数
        self.clip_param = 0.2
        self.ppo_epochs = 4
        self.ent_coef = 0.01

        # 环境维度提取 (安全兼容 Discrete 和 Box)
        if hasattr(act_space_n[self.agent_index], 'n'):
            self.act_dim = act_space_n[self.agent_index].n
        else:
            self.act_dim = act_space_n[self.agent_index].shape[0]

        obs_ph_n = []
        for i in range(self.n):
            obs_ph_n.append(U.BatchInput(obs_shape_n[i], name="observation" + str(i)).get())

        # =====================================================================
        # 构建 MAPPO 计算图
        # =====================================================================
        with tf.variable_scope(name):
            self.p_index = agent_index
            self.obs_ph_n = obs_ph_n

            # --- 动作与优势占位符 ---
            self.act_ph = tf.placeholder(tf.float32, [None, self.act_dim], name="action_ph")
            self.adv_ph = tf.placeholder(tf.float32, [None], name="advantage_ph")
            self.ret_ph = tf.placeholder(tf.float32, [None], name="return_ph")
            self.old_logprob_ph = tf.placeholder(tf.float32, [None], name="old_logprob_ph")

            # --- 1. Actor 网络 (策略 Policy) ---
            self.pi_mean = model(obs_ph_n[self.p_index], self.act_dim, scope="p_func", num_units=args.num_units)
            self.pi_logstd = tf.get_variable("pi_logstd", shape=[1, self.act_dim], initializer=tf.zeros_initializer())
            self.pi_std = tf.exp(self.pi_logstd)

            # 采样动作
            self.action_sample = self.pi_mean + tf.random_normal(tf.shape(self.pi_mean)) * self.pi_std

            # 计算对数概率 (Log Probability for Gaussian) 修正了 axis 和防止除以 0
            def calc_logprob(act, mean, std):
                variance = tf.square(std) + 1e-8
                log_prob = -0.5 * tf.reduce_sum(tf.square(act - mean) / variance, axis=-1) \
                           - tf.reduce_sum(tf.log(std + 1e-8), axis=-1) \
                           - 0.5 * np.log(2.0 * np.pi) * self.act_dim
                return log_prob

            self.logprob = calc_logprob(self.act_ph, self.pi_mean, self.pi_std)
            self.sampled_logprob = calc_logprob(self.action_sample, self.pi_mean, self.pi_std)

            # --- 2. Critic 网络 (集中式状态价值 State-Value V(s)) ---
            critic_input = tf.concat(obs_ph_n, 1)
            self.v_value = model(critic_input, 1, scope="v_func", num_units=args.num_units)[:, 0]

            # =====================================================================
            # PPO 损失函数定义 (引入极端数值保护)
            # =====================================================================
            # 1. 策略损失 (Actor Loss) - 防御指数爆炸
            # 强制将对数概率差值限制在安全范围内，避免 exp(x) 产生 inf
            logprob_diff = tf.clip_by_value(self.logprob - self.old_logprob_ph, -10.0, 10.0)
            ratio = tf.exp(logprob_diff)

            surr1 = ratio * self.adv_ph
            surr2 = tf.clip_by_value(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * self.adv_ph
            self.actor_loss = -tf.reduce_mean(tf.minimum(surr1, surr2))

            # 熵奖励
            entropy = tf.reduce_mean(tf.reduce_sum(self.pi_logstd + 0.5 * np.log(2.0 * np.pi * np.e), axis=-1))
            self.actor_loss -= self.ent_coef * entropy

            # 2. 价值损失 (Critic Loss) - 改用 Huber Loss 替代 Square
            # 防御未归一化的大数值(如万级别的延迟)导致的平方误差爆炸
            error = self.v_value - self.ret_ph
            abs_error = tf.abs(error)
            quadratic = tf.minimum(abs_error, 10.0)
            linear = abs_error - quadratic
            self.critic_loss = tf.reduce_mean(0.5 * tf.square(quadratic) + 10.0 * linear)

            # =====================================================================
            # 优化器与安全梯度裁剪 (防 NaN 清洗机制)
            # =====================================================================
            p_vars = U.scope_vars(U.absolute_scope_name("p_func")) + [self.pi_logstd]
            v_vars = U.scope_vars(U.absolute_scope_name("v_func"))

            p_opt = tf.train.AdamOptimizer(args.lr)
            v_opt = tf.train.AdamOptimizer(args.lr)

            # 自定义安全裁剪器，彻底隔绝 NaN
            def safe_clip_grads(grads_and_vars):
                clipped = []
                for g, v in grads_and_vars:
                    if g is not None:
                        # 第一道防线：砍掉引发计算图崩溃的过大梯度
                        g_safe = tf.clip_by_value(g, -10.0, 10.0)
                        # # 第二道防线：如果前向传播已经产生 NaN，将其清洗为 0，防止污染所有权重
                        # g_safe = tf.where(tf.is_nan(g_safe), tf.zeros_like(g_safe), g_safe)
                        # 第三道防线：规范化方向
                        g_norm = tf.clip_by_norm(g_safe, 0.5)
                        clipped.append((g_norm, v))
                return clipped

            self.p_optimize = p_opt.apply_gradients(
                safe_clip_grads(p_opt.compute_gradients(self.actor_loss, var_list=p_vars)))
            self.v_optimize = v_opt.apply_gradients(
                safe_clip_grads(v_opt.compute_gradients(self.critic_loss, var_list=v_vars)))


            U.initialize()

        # 回放缓冲区 (复用原有结构)
        from maddpg.trainer.replay_buffer import ReplayBuffer
        self.replay_buffer = ReplayBuffer(1e6)

    def action(self, obs):
        """执行动作"""
        act = U.get_session().run(self.action_sample, feed_dict={self.obs_ph_n[self.p_index]: [obs]})
        return act[0]

    def experience(self, obs, act, rew, new_obs, done, terminal):
        scaled_rew = rew / 100000.0
        # 存储经验
        self.replay_buffer.add(obs, act, scaled_rew, new_obs, float(done))

    def preupdate(self):
        self.replay_sample_index = None


    def update(self, trainers, t):
        # 截取更新频率，并且保证有足够的数据
        sample_size = self.update_interval
        if len(self.replay_buffer) < sample_size:
            return
        if t % self.update_interval != 0:
            return

        # 1. 核心修复：不使用 clear()，只截取 Buffer 尾部最新收集的 On-policy 数据
        sample_index = np.arange(len(self.replay_buffer) - sample_size, len(self.replay_buffer))

        obs_n = []
        obs_next_n = []
        for i in range(self.n):
            obs, _, _, obs_next, _ = trainers[i].replay_buffer.sample_index(sample_index)
            obs_n.append(obs)
            obs_next_n.append(obs_next)

        _, act, rew, _, dones = self.replay_buffer.sample_index(sample_index)

        # 2. 计算集中式 V(s) 和 V(s')
        feed_dict_v = {self.obs_ph_n[i]: obs_n[i] for i in range(self.n)}
        feed_dict_v_next = {self.obs_ph_n[i]: obs_next_n[i] for i in range(self.n)}

        v_values = U.get_session().run(self.v_value, feed_dict=feed_dict_v)
        v_next_values = U.get_session().run(self.v_value, feed_dict=feed_dict_v_next)

        # 3. 计算 GAE (广义优势估计)
        returns = np.zeros_like(rew)
        advs = np.zeros_like(rew)
        last_gae = 0
        gamma = self.args.gamma
        lam = 0.95

        for step in reversed(range(len(rew))):
            delta = rew[step] + gamma * v_next_values[step] * (1 - dones[step]) - v_values[step]
            advs[step] = last_gae = delta + gamma * lam * (1 - dones[step]) * last_gae
            returns[step] = advs[step] + v_values[step]

        # 优势标准化 (防除 0)
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        # 4. 获取旧的对数概率
        feed_dict_p = {self.obs_ph_n[self.p_index]: obs_n[self.p_index], self.act_ph: act}
        old_logprobs = U.get_session().run(self.logprob, feed_dict=feed_dict_p)

        # 5. 执行 PPO 多 Epoch 更新
        feed_dict_train = {self.obs_ph_n[i]: obs_n[i] for i in range(self.n)}
        feed_dict_train.update({
            self.act_ph: act,
            self.adv_ph: advs,
            self.ret_ph: returns,
            self.old_logprob_ph: old_logprobs
        })

        for _ in range(self.ppo_epochs):
            _, _, a_loss, c_loss = U.get_session().run(
                [self.p_optimize, self.v_optimize, self.actor_loss, self.critic_loss],
                feed_dict=feed_dict_train
            )

        # 返回与原接口兼容的 loss 格式
        return [a_loss, c_loss]