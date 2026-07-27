"""Branching MADQN baseline for five MultiDiscrete destination heads."""

import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

import maddpg.common.tf_util as U
from maddpg import AgentTrainer
from maddpg.trainer.replay_buffer import ReplayBuffer


def _paired_vars(source_vars, target_vars):
    source = sorted(source_vars, key=lambda value: value.name)
    target = sorted(target_vars, key=lambda value: value.name)
    if len(source) != len(target):
        raise ValueError(
            'Source/target variable counts differ: %d versus %d'
            % (len(source), len(target)))
    return list(zip(source, target))


def _soft_update(source_vars, target_vars, tau):
    ops = [
        target.assign((1.0 - tau) * target + tau * source)
        for source, target in _paired_vars(source_vars, target_vars)
    ]
    return U.function([], [], updates=[tf.group(*ops)])


def _hard_update(source_vars, target_vars):
    ops = [
        target.assign(source)
        for source, target in _paired_vars(source_vars, target_vars)
    ]
    return U.function([], [], updates=[tf.group(*ops)])


class MADQNAgentTrainer(AgentTrainer):
    """Independent five-branch DQN for one agent."""

    def __init__(self, name, model, obs_shape_n, act_space_n,
                 agent_index, args):
        self.name = name
        self.agent_index = int(agent_index)
        self.args = args
        self.update_every = int(getattr(args, 'update_every', 10))
        self.target_tau = float(getattr(args, 'target_tau', 0.01))

        action_space = act_space_n[self.agent_index]
        if not hasattr(action_space, 'nvec'):
            raise TypeError('MADQN requires MultiDiscrete action spaces')
        self.nvec = np.asarray(action_space.nvec, dtype=np.int32)
        self.num_heads = int(len(self.nvec))
        total_q_dim = int(np.sum(self.nvec))

        self.obs_ph = U.BatchInput(
            obs_shape_n[self.agent_index], name='observation').get()
        self.action_ph = tf.placeholder(
            tf.int32, [None, self.num_heads], name='action')
        self.target_ph = tf.placeholder(
            tf.float32, [None], name='target')
        self.lr_ph = tf.placeholder(
            tf.float32, shape=[], name='learning_rate')

        with tf.variable_scope(self.name):
            q_flat = model(
                self.obs_ph, total_q_dim,
                scope='q_func', num_units=args.num_units)
            q_vars = U.scope_vars(
                U.absolute_scope_name('q_func'), trainable_only=True)
            q_heads = tf.split(
                q_flat, self.nvec.tolist(), axis=-1)

            action_columns = tf.unstack(self.action_ph, axis=-1)
            selected_q = []
            for head, column, categories in zip(
                    q_heads, action_columns, self.nvec):
                one_hot = tf.one_hot(
                    column, depth=int(categories), dtype=tf.float32)
                selected_q.append(
                    tf.reduce_sum(head * one_hot, axis=1))
            q_selected = tf.add_n(selected_q)

            greedy_action = tf.stack([
                tf.argmax(head, axis=1, output_type=tf.int32)
                for head in q_heads
            ], axis=-1)

            td_error = q_selected - self.target_ph
            q_loss = tf.reduce_mean(
                U.huber_loss(td_error, delta=10.0))
            optimizer = tf.train.AdamOptimizer(
                learning_rate=self.lr_ph,
                name='%s_q_adam' % self.name)
            train_op = U.minimize_and_clip(
                optimizer, q_loss, q_vars,
                float(getattr(args, 'grad_clip', 0.5)))

            target_flat = model(
                self.obs_ph, total_q_dim,
                scope='target_q_func', num_units=args.num_units)
            target_vars = U.scope_vars(
                U.absolute_scope_name('target_q_func'),
                trainable_only=True)
            target_heads = tf.split(
                target_flat, self.nvec.tolist(), axis=-1)
            target_max_q = tf.add_n([
                tf.reduce_max(head, axis=1)
                for head in target_heads
            ])

            self.train_fn = U.function(
                [self.obs_ph, self.action_ph,
                 self.target_ph, self.lr_ph],
                q_loss, updates=[train_op])
            self.greedy_fn = U.function(
                [self.obs_ph], greedy_action)
            self.target_max_fn = U.function(
                [self.obs_ph], target_max_q)
            self.q_update = _soft_update(
                q_vars, target_vars, self.target_tau)
            self.q_hard_update = _hard_update(
                q_vars, target_vars)

        self.replay_buffer = ReplayBuffer(1e6)
        self.max_replay_buffer_len = int(args.batch_size)
        self.replay_sample_index = None

    def initialize_targets(self):
        self.q_hard_update()

    def action(self, obs):
        return np.asarray(
            self.greedy_fn(
                np.asarray(obs, dtype=np.float32)[None])[0],
            dtype=np.int32)

    def deterministic_action(self, obs):
        return self.action(obs)

    def experience(self, obs, act, rew, new_obs, done, terminal):
        self.replay_buffer.add(
            np.asarray(obs, dtype=np.float32),
            np.asarray(act, dtype=np.int32),
            float(rew),
            np.asarray(new_obs, dtype=np.float32),
            float(done or terminal))

    def preupdate(self):
        self.replay_sample_index = None

    def update(self, agents, t, learning_rate=None):
        del agents
        if len(self.replay_buffer) < self.max_replay_buffer_len:
            return None
        if t <= 0 or t % self.update_every != 0:
            return None

        lr = (
            float(self.args.lr)
            if learning_rate is None
            else float(learning_rate)
        )
        index = self.replay_buffer.make_index(
            int(self.args.batch_size))
        obs, act, rew, obs_next, done = (
            self.replay_buffer.sample_index(index))

        obs = np.asarray(obs, dtype=np.float32)
        act = np.asarray(act, dtype=np.int32)
        rew = np.asarray(rew, dtype=np.float32)
        obs_next = np.asarray(obs_next, dtype=np.float32)
        done = np.asarray(done, dtype=np.float32)

        max_q_next = np.asarray(
            self.target_max_fn(obs_next), dtype=np.float32)
        target_q = (
            rew
            + float(self.args.gamma)
            * (1.0 - done)
            * max_q_next
        )

        q_loss = self.train_fn(obs, act, target_q, lr)
        self.q_update()

        return [
            float(q_loss),
            float(np.mean(target_q)),
            float(np.mean(rew)),
            float(np.mean(max_q_next)),
            float(np.std(target_q)),
        ]
