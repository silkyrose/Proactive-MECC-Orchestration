import numpy as np
import tensorflow.compat.v1 as tf

import maddpg.common.tf_util as U
from maddpg.common.distributions import make_pdtype
from maddpg.trainer.replay_buffer import ReplayBuffer


class MAPPOAgentTrainer(object):
    """Categorical MAPPO baseline for the same MultiDiscrete offloading action."""

    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args,
                 local_q_func=False):
        del local_q_func
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.update_interval = args.ppo_batch_size
        self.clip_param = args.ppo_clip
        self.ppo_epochs = args.ppo_epochs
        self.ent_coef = args.ppo_entropy_coef
        self.gae_lambda = args.gae_lambda

        self.pdtype = make_pdtype(act_space_n[agent_index])
        self.action_shape = self.pdtype.sample_shape()
        self.param_dim = int(self.pdtype.param_shape()[0])

        obs_ph_n = [U.BatchInput(shape, name='observation%d' % i).get()
                    for i, shape in enumerate(obs_shape_n)]

        with tf.variable_scope(name):
            self.p_index = agent_index
            self.obs_ph_n = obs_ph_n
            self.act_ph = self.pdtype.sample_placeholder([None], name='action')
            self.adv_ph = tf.placeholder(tf.float32, [None], name='advantage')
            self.ret_ph = tf.placeholder(tf.float32, [None], name='return')
            self.old_logprob_ph = tf.placeholder(tf.float32, [None], name='old_logprob')

            logits = model(obs_ph_n[self.p_index], self.param_dim,
                           scope='p_func', num_units=args.num_units)
            self.policy = self.pdtype.pdfromflat(logits)
            self.action_sample = self.policy.sample()
            self.action_mode = self.policy.mode()
            self.logprob = -self.policy.neglogp(self.act_ph)
            entropy = tf.reduce_mean(self.policy.entropy())

            critic_input = tf.concat(obs_ph_n, axis=1)
            self.v_value = model(critic_input, 1, scope='v_func',
                                 num_units=args.num_units)[:, 0]

            log_ratio = tf.clip_by_value(
                self.logprob - self.old_logprob_ph, -10.0, 10.0)
            ratio = tf.exp(log_ratio)
            surrogate_1 = ratio * self.adv_ph
            surrogate_2 = tf.clip_by_value(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * self.adv_ph
            self.actor_loss = (-tf.reduce_mean(tf.minimum(surrogate_1, surrogate_2))
                               - self.ent_coef * entropy)

            value_error = self.v_value - self.ret_ph
            abs_error = tf.abs(value_error)
            quadratic = tf.minimum(abs_error, 10.0)
            linear = abs_error - quadratic
            self.critic_loss = tf.reduce_mean(
                0.5 * tf.square(quadratic) + 10.0 * linear)

            p_vars = U.scope_vars(U.absolute_scope_name('p_func'))
            v_vars = U.scope_vars(U.absolute_scope_name('v_func'))
            p_opt = tf.train.AdamOptimizer(args.lr)
            v_opt = tf.train.AdamOptimizer(args.lr)

            def clipped_apply(optimizer, loss, variables):
                grads_and_vars = optimizer.compute_gradients(loss, var_list=variables)
                valid = [(g, v) for g, v in grads_and_vars if g is not None]
                grads, variables = zip(*valid)
                clipped, _ = tf.clip_by_global_norm(grads, 0.5)
                return optimizer.apply_gradients(zip(clipped, variables))

            self.p_optimize = clipped_apply(p_opt, self.actor_loss, p_vars)
            self.v_optimize = clipped_apply(v_opt, self.critic_loss, v_vars)

        self.replay_buffer = ReplayBuffer(1e6)
        self.replay_sample_index = None

    def action(self, obs):
        action = U.get_session().run(
            self.action_sample,
            feed_dict={self.obs_ph_n[self.p_index]: [obs]})
        return np.asarray(action[0], dtype=np.int32)

    def deterministic_action(self, obs):
        action = U.get_session().run(
            self.action_mode,
            feed_dict={self.obs_ph_n[self.p_index]: [obs]})
        return np.asarray(action[0], dtype=np.int32)
    def experience(self, obs, act, rew, new_obs, done, terminal):
        # train.py applies the same fixed reward scaling to every algorithm.
        self.replay_buffer.add(obs, np.asarray(act, dtype=np.int32), float(rew),
                               new_obs, float(done or terminal))

    def preupdate(self):
        self.replay_sample_index = None

    def update(self, trainers, t):
        sample_size = self.update_interval
        if len(self.replay_buffer) < sample_size or t % sample_size != 0:
            return None

        sample_index = np.arange(len(self.replay_buffer) - sample_size,
                                 len(self.replay_buffer))
        obs_n = []
        obs_next_n = []
        for trainer in trainers:
            obs, _, _, obs_next, _ = trainer.replay_buffer.sample_index(sample_index)
            obs_n.append(obs)
            obs_next_n.append(obs_next)

        _, act, rew, _, dones = self.replay_buffer.sample_index(sample_index)
        act = np.asarray(act, dtype=np.int32)
        rew = np.asarray(rew, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)

        feed_v = {self.obs_ph_n[i]: obs_n[i] for i in range(self.n)}
        feed_v_next = {self.obs_ph_n[i]: obs_next_n[i] for i in range(self.n)}
        values = U.get_session().run(self.v_value, feed_dict=feed_v)
        next_values = U.get_session().run(self.v_value, feed_dict=feed_v_next)

        returns = np.zeros_like(rew, dtype=np.float32)
        advantages = np.zeros_like(rew, dtype=np.float32)
        last_gae = 0.0
        for step in reversed(range(len(rew))):
            nonterminal = 1.0 - dones[step]
            delta = (rew[step] + self.args.gamma * next_values[step] * nonterminal
                     - values[step])
            last_gae = (delta + self.args.gamma * self.gae_lambda
                        * nonterminal * last_gae)
            advantages[step] = last_gae
            returns[step] = last_gae + values[step]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        old_feed = {self.obs_ph_n[self.p_index]: obs_n[self.p_index],
                    self.act_ph: act}
        old_logprobs = U.get_session().run(self.logprob, feed_dict=old_feed)

        train_feed = {self.obs_ph_n[i]: obs_n[i] for i in range(self.n)}
        train_feed.update({
            self.act_ph: act,
            self.adv_ph: advantages,
            self.ret_ph: returns,
            self.old_logprob_ph: old_logprobs,
        })

        actor_loss = critic_loss = None
        for _ in range(self.ppo_epochs):
            _, _, actor_loss, critic_loss = U.get_session().run(
                [self.p_optimize, self.v_optimize,
                 self.actor_loss, self.critic_loss],
                feed_dict=train_feed)
        return [actor_loss, critic_loss]