import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

import maddpg.common.tf_util as U
from maddpg import AgentTrainer
from maddpg.common.distributions import make_pdtype
from maddpg.trainer.replay_buffer import ReplayBuffer

MATH_REVISION = 'user-ttur-c2-a4-factorized-kl005-v39'
ACTOR_KL_BETA = 0.05
ACTOR_KL_HEAD_REDUCTION = 'mean'
CRITIC_HUBER_DELTA = 1.0
TWIN_CRITIC_LOSS_REDUCTION = 'mean'


def discount_with_dones(rewards, dones, gamma):
    discounted = []
    running = 0.0
    for reward, done in zip(rewards[::-1], dones[::-1]):
        running = float(reward) + gamma * running * (1.0 - float(done))
        discounted.append(running)
    return discounted[::-1]


def _paired_vars(source_vars, target_vars):
    source = sorted(source_vars, key=lambda value: value.name)
    target = sorted(target_vars, key=lambda value: value.name)
    if len(source) != len(target):
        raise ValueError(
            'Source/target variable counts differ: %d versus %d' %
            (len(source), len(target)))
    return list(zip(source, target))


def make_update_exp(source_vars, target_vars, tau):
    """Create a Polyak update with target <- (1-tau) target + tau source."""
    assignments = [
        target.assign((1.0 - tau) * target + tau * source)
        for source, target in _paired_vars(source_vars, target_vars)
    ]
    return U.function([], [], updates=[tf.group(*assignments)])


def make_hard_update_exp(source_vars, target_vars):
    assignments = [
        target.assign(source)
        for source, target in _paired_vars(source_vars, target_vars)
    ]
    return U.function([], [], updates=[tf.group(*assignments)])


def _action_features(pdtype, action):
    """Represent MultiDiscrete destinations as non-ordinal one-hot vectors."""
    if hasattr(pdtype, 'ncats'):
        columns = tf.unstack(tf.cast(action, tf.int32), axis=-1)
        one_hots = [
            tf.one_hot(column, int(ncat), dtype=tf.float32)
            for column, ncat in zip(columns, pdtype.ncats)
        ]
        return tf.concat(one_hots, axis=-1)
    return tf.cast(action, tf.float32)


def _straight_through_action_features(logits, pdtype, temperature=1.0):
    """Deterministic straight-through categorical action features.

    Forward pass:
        hard argmax for every destination head.

    Backward pass:
        gradient of the corresponding temperature-softmax.

    No Gumbel/random noise is injected here. Exploration already happens in
    train.py through the single explicit epsilon-greedy behavior process, so
    adding a second stochastic process inside the actor gradient only raises
    gradient variance and can push an already-good policy away from its mode.
    """
    if not hasattr(pdtype, 'ncats'):
        raise TypeError(
            'Stable discrete MADDPG expects MultiDiscrete action heads')

    split_sizes = [int(value) for value in pdtype.ncats]
    heads = tf.split(logits, split_sizes, axis=-1)
    features = []

    for head in heads:
        soft = tf.nn.softmax(
            head / float(temperature), axis=-1)
        hard_index = tf.argmax(
            head, axis=-1, output_type=tf.int32)
        hard = tf.one_hot(
            hard_index,
            depth=int(head.shape[-1]),
            dtype=tf.float32)
        features.append(
            tf.stop_gradient(hard - soft) + soft)

    return tf.concat(features, axis=-1)


def p_train(make_obs_ph_n, act_space_n, p_index, p_func, q_func,
            optimizer, grad_norm_clipping=None, local_q_func=False,
            num_units=64, scope='trainer', reuse=None, lr_ph=None,
            target_tau=0.01):
    with tf.variable_scope(scope, reuse=reuse):
        act_pdtype_n = [make_pdtype(space) for space in act_space_n]
        obs_ph_n = make_obs_ph_n
        act_ph_n = [
            act_pdtype_n[i].sample_placeholder(
                [None], name='action%d' % i)
            for i in range(len(act_space_n))
        ]

        p_input = obs_ph_n[p_index]
        param_dim = int(act_pdtype_n[p_index].param_shape()[0])
        logits = p_func(
            p_input, param_dim, scope='p_func', num_units=num_units)
        p_func_vars = U.scope_vars(
            U.absolute_scope_name('p_func'), trainable_only=True)
        act_pd = act_pdtype_n[p_index].pdfromflat(logits)

        mode_action = act_pd.mode()
        p_reg = tf.reduce_mean(tf.square(act_pd.flatparam()))

        action_features_n = [
            _action_features(pdtype, action)
            for pdtype, action in zip(act_pdtype_n, act_ph_n)
        ]
        action_features_n[p_index] = _straight_through_action_features(
            logits, act_pdtype_n[p_index], temperature=1.0)

        if local_q_func:
            q_input = tf.concat(
                [obs_ph_n[p_index], action_features_n[p_index]], axis=1)
        else:
            q_input = tf.concat(obs_ph_n + action_features_n, axis=1)

        # 强制 Actor 只使用第一个 Critic (q_func_1) 的梯度进行上升
        q_value = q_func(
            q_input, 1, scope='q_func_1', reuse=True,
            num_units=num_units)[:, 0]
        policy_gradient_loss = -tf.reduce_mean(q_value)

        target_logits = p_func(
            p_input, param_dim, scope='target_p_func',
            num_units=num_units)
        target_p_vars = U.scope_vars(
            U.absolute_scope_name('target_p_func'), trainable_only=True)
        target_pd = act_pdtype_n[p_index].pdfromflat(target_logits)
        target_act = U.function([obs_ph_n[p_index]], target_pd.mode())

        # === 正确的 MultiDiscrete KL 散度约束 ===
        split_sizes = [int(value) for value in act_pdtype_n[p_index].ncats]
        current_heads = tf.split(logits, split_sizes, axis=-1)
        target_heads = tf.split(tf.stop_gradient(target_logits), split_sizes, axis=-1)

        kl_divergences = []
        for c_head, t_head in zip(current_heads, target_heads):
            soft_current = tf.nn.softmax(c_head, axis=-1)
            soft_target = tf.nn.softmax(t_head, axis=-1)

            kl = tf.reduce_sum(
                soft_target * (tf.math.log(soft_target + 1e-8) - tf.math.log(soft_current + 1e-8)),
                axis=-1
            )
            kl_divergences.append(kl)

        # Average over both batch samples and the five independent heads.
        # Summing the heads would make beta=0.05 behave like roughly 0.25.
        mean_kl = tf.reduce_mean(
            tf.stack(kl_divergences, axis=-1))

        # User-selected mild trust-region coefficient.
        beta = ACTOR_KL_BETA

        loss = (
            policy_gradient_loss
            + 1e-3 * p_reg
            + beta * mean_kl
        )

        optimize_expr = U.minimize_and_clip(
            optimizer, loss, p_func_vars, grad_norm_clipping)

        inputs = obs_ph_n + act_ph_n
        if lr_ph is not None:
            inputs.append(lr_ph)
        train = U.function(inputs=inputs, outputs=loss,
                           updates=[optimize_expr])
        act = U.function([obs_ph_n[p_index]], mode_action)
        mode_act = U.function([obs_ph_n[p_index]], mode_action)
        p_values = U.function([obs_ph_n[p_index]], logits)

        soft_update = make_update_exp(
            p_func_vars, target_p_vars, tau=float(target_tau))
        hard_update = make_hard_update_exp(p_func_vars, target_p_vars)

        debug = {
            'p_values': p_values,
            'mode_act': mode_act,
            'target_act': target_act,
        }
        return act, train, soft_update, hard_update, debug


def q_train(make_obs_ph_n, act_space_n, q_index, q_func, optimizer,
            grad_norm_clipping=None, local_q_func=False, scope='trainer',
            reuse=None, num_units=64, lr_ph=None, target_tau=0.01):
    with tf.variable_scope(scope, reuse=reuse):
        act_pdtype_n = [make_pdtype(space) for space in act_space_n]
        obs_ph_n = make_obs_ph_n
        act_ph_n = [
            act_pdtype_n[i].sample_placeholder(
                [None], name='action%d' % i)
            for i in range(len(act_space_n))
        ]
        target_ph = tf.placeholder(tf.float32, [None], name='target')

        action_features_n = [
            _action_features(pdtype, action)
            for pdtype, action in zip(act_pdtype_n, act_ph_n)
        ]
        if local_q_func:
            q_input = tf.concat(
                [obs_ph_n[q_index], action_features_n[q_index]], axis=1)
        else:
            q_input = tf.concat(obs_ph_n + action_features_n, axis=1)

        # === 核心增加：实例化双在线 Critic ===
        q_value_1 = q_func(q_input, 1, scope='q_func_1', num_units=num_units)[:, 0]
        q_value_2 = q_func(q_input, 1, scope='q_func_2', num_units=num_units)[:, 0]

        q_func_vars_1 = U.scope_vars(U.absolute_scope_name('q_func_1'), trainable_only=True)
        q_func_vars_2 = U.scope_vars(U.absolute_scope_name('q_func_2'), trainable_only=True)
        q_func_vars = q_func_vars_1 + q_func_vars_2

        # Robust Twin-Q regression. Average the two critics so introducing
        # Q2 does not silently double the critic gradient scale.
        td_error_1 = q_value_1 - target_ph
        td_error_2 = q_value_2 - target_ph

        q_loss_1 = tf.reduce_mean(
            U.huber_loss(
                td_error_1,
                delta=CRITIC_HUBER_DELTA))
        q_loss_2 = tf.reduce_mean(
            U.huber_loss(
                td_error_2,
                delta=CRITIC_HUBER_DELTA))

        q_reg_1 = tf.reduce_mean(tf.square(q_value_1))
        q_reg_2 = tf.reduce_mean(tf.square(q_value_2))

        q_loss = 0.5 * (q_loss_1 + q_loss_2)
        q_reg = 0.5 * (q_reg_1 + q_reg_2)
        loss = q_loss + 1e-3 * q_reg

        optimize_expr = U.minimize_and_clip(
            optimizer, loss, q_func_vars,
            grad_norm_clipping)

        inputs = obs_ph_n + act_ph_n + [target_ph]
        if lr_ph is not None:
            inputs.append(lr_ph)
        train = U.function(inputs=inputs, outputs=loss, updates=[optimize_expr])
        q_values = U.function(obs_ph_n + act_ph_n, [q_value_1, q_value_2])

        # === 核心增加：实例化双目标 Critic ===
        target_q_1 = q_func(q_input, 1, scope='target_q_func_1', num_units=num_units)[:, 0]
        target_q_2 = q_func(q_input, 1, scope='target_q_func_2', num_units=num_units)[:, 0]

        target_q_vars_1 = U.scope_vars(U.absolute_scope_name('target_q_func_1'), trainable_only=True)
        target_q_vars_2 = U.scope_vars(U.absolute_scope_name('target_q_func_2'), trainable_only=True)
        target_q_vars = target_q_vars_1 + target_q_vars_2

        target_q_values = U.function(obs_ph_n + act_ph_n, [target_q_1, target_q_2])

        soft_update = make_update_exp(q_func_vars, target_q_vars, tau=float(target_tau))
        hard_update = make_hard_update_exp(q_func_vars, target_q_vars)

        return train, soft_update, hard_update, {
            'q_values': q_values,
            'target_q_values': target_q_values,
        }


class MADDPGAgentTrainer(AgentTrainer):
    """Discrete MADDPG for five workflow-destination categorical heads."""

    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index,
                 args, local_q_func=False):
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.update_every = int(getattr(args, 'update_every', 4))
        self.target_tau = float(getattr(args, 'target_tau', 0.01))
        self.policy_delay = max(
            int(getattr(args, 'policy_delay', 2)), 1)
        self.critic_update_count = 0
        self.last_p_loss = float('nan')

        obs_ph_n = [
            U.BatchInput(obs_shape_n[i], name='observation%d' % i).get()
            for i in range(self.n)
        ]
        # Actor and critic need independent step sizes. A shared 1e-3 rate
        # makes the actor move as aggressively as the critic and was one source
        # of policy regression after good intermediate solutions.
        self.q_lr_ph = tf.placeholder(
            tf.float32, shape=[], name='%s_critic_learning_rate' % name)
        self.p_lr_ph = tf.placeholder(
            tf.float32, shape=[], name='%s_actor_learning_rate' % name)

        q_optimizer = tf.train.AdamOptimizer(
            learning_rate=self.q_lr_ph, name='%s_q_adam' % name)
        p_optimizer = tf.train.AdamOptimizer(
            learning_rate=self.p_lr_ph, name='%s_p_adam' % name)

        (self.q_train, self.q_update, self.q_hard_update,
         self.q_debug) = q_train(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            q_index=agent_index,
            q_func=model,
            optimizer=q_optimizer,
            grad_norm_clipping=float(getattr(args, 'grad_clip', 0.5)),
            local_q_func=local_q_func,
            num_units=args.num_units,
            lr_ph=self.q_lr_ph,
            target_tau=self.target_tau,
        )

        (self.act, self.p_train, self.p_update, self.p_hard_update,
         self.p_debug) = p_train(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            p_index=agent_index,
            p_func=model,
            q_func=model,
            optimizer=p_optimizer,
            grad_norm_clipping=float(getattr(args, 'grad_clip', 0.5)),
            local_q_func=local_q_func,
            num_units=args.num_units,
            lr_ph=self.p_lr_ph,
            target_tau=self.target_tau,
        )

        self.replay_buffer = ReplayBuffer(1e6)
        self.max_replay_buffer_len = int(args.batch_size)
        self.replay_sample_index = None

    def initialize_targets(self):
        """Hard-copy online networks after variable initialization."""
        self.p_hard_update()
        self.q_hard_update()

    def action(self, obs):
        return np.asarray(self.act(obs[None])[0], dtype=np.int32)

    def deterministic_action(self, obs):
        return np.asarray(
            self.p_debug['mode_act'](obs[None])[0], dtype=np.int32)

    def experience(self, obs, act, rew, new_obs, done, terminal):
        self.replay_buffer.add(
            np.asarray(obs, dtype=np.float32),
            np.asarray(act, dtype=np.int32),
            float(rew),
            np.asarray(new_obs, dtype=np.float32),
            float(done or terminal))

    def preupdate(self):
        self.replay_sample_index = None

    def update(
            self, agents, t, learning_rate=None,
            actor_learning_rate=None, critic_learning_rate=None):
        if len(self.replay_buffer) < self.max_replay_buffer_len:
            return None
        if t <= 0 or t % self.update_every != 0:
            return None

        if critic_learning_rate is None:
            critic_learning_rate = float(learning_rate) if learning_rate is not None else float(
                getattr(self.args, 'critic_lr', self.args.lr))
        if actor_learning_rate is None:
            actor_learning_rate = float(learning_rate) if learning_rate is not None else float(
                getattr(self.args, 'actor_lr', self.args.lr))

        lengths = [len(agent.replay_buffer) for agent in agents]
        if min(lengths) < self.args.batch_size:
            return None

        self.replay_sample_index = self.replay_buffer.make_index(self.args.batch_size)
        index = self.replay_sample_index

        obs_n, obs_next_n, act_n = [], [], []
        for agent in agents:
            obs, act, _, obs_next, _ = agent.replay_buffer.sample_index(index)
            obs_n.append(np.asarray(obs, dtype=np.float32))
            obs_next_n.append(np.asarray(obs_next, dtype=np.float32))
            act_n.append(np.asarray(act, dtype=np.int32))

        _, _, rew, _, done = self.replay_buffer.sample_index(index)
        rew = np.asarray(rew, dtype=np.float32)
        done = np.asarray(done, dtype=np.float32)

        target_act_next_n = [
            agent.p_debug['target_act'](obs_next_n[i])
            for i, agent in enumerate(agents)
        ]

        # === 核心增加：接收双目标 Q，并取 Min 压制高估 ===
        target_q_next_1, target_q_next_2 = self.q_debug['target_q_values'](*(obs_next_n + target_act_next_n))
        target_q_next_min = np.minimum(target_q_next_1, target_q_next_2)
        target_q = rew + self.args.gamma * (1.0 - done) * target_q_next_min

        q_loss = self.q_train(*(obs_n + act_n + [target_q, float(critic_learning_rate)]))
        self.q_update()
        self.critic_update_count += 1

        actor_updated = (self.critic_update_count % self.policy_delay == 0)
        if actor_updated:
            p_loss = self.p_train(*(obs_n + act_n + [float(actor_learning_rate)]))
            self.p_update()
            self.last_p_loss = float(p_loss)

        return [
            float(q_loss),
            float(self.last_p_loss),
            float(np.mean(target_q)),
            float(np.mean(rew)),
            float(np.mean(target_q_next_min)),
            float(np.std(target_q)),
        ]