import numpy as np
import tensorflow.compat.v1 as tf

import maddpg.common.tf_util as U
from maddpg.common.distributions import make_pdtype
from maddpg.trainer.replay_buffer import ReplayBuffer


class MAPPOAgentTrainer(object):
    """Five-head categorical MAPPO with a centralized value function.

    The environment executes five integer destination decisions.  Capacity is
    supplied by the external Forecast-MC provisioning layer and is deliberately
    not represented as a sixth actor action.
    """

    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args,
                 local_q_func=False):
        del local_q_func
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        self.update_interval = int(args.ppo_batch_size)
        self.clip_param = float(args.ppo_clip)
        self.ppo_epochs = int(args.ppo_epochs)
        self.ent_coef = float(args.ppo_entropy_coef)
        self.gae_lambda = float(args.gae_lambda)
        self.minibatch_size = int(getattr(args, 'ppo_minibatch_size', 256))
        self.grad_clip = float(getattr(args, 'ppo_grad_clip', 0.5))
        self.target_kl = float(getattr(args, 'ppo_target_kl', 0.03))
        actor_lr = float(getattr(args, 'ppo_actor_lr', getattr(args, 'lr', 3e-4)))
        critic_lr = float(getattr(args, 'ppo_critic_lr', actor_lr))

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
            entropy_per_sample = self.policy.entropy()
            self.entropy = tf.reduce_mean(entropy_per_sample)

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
                               - self.ent_coef * self.entropy)
            self.approx_kl = tf.reduce_mean(self.old_logprob_ph - self.logprob)
            self.clip_fraction = tf.reduce_mean(tf.cast(
                tf.greater(tf.abs(ratio - 1.0), self.clip_param), tf.float32))

            # Huber value loss keeps the shared /10 reward scale numerically stable
            # without introducing an algorithm-specific reward transformation.
            value_error = self.v_value - self.ret_ph
            self.critic_loss = tf.reduce_mean(U.huber_loss(value_error, delta=10.0))

            p_vars = U.scope_vars(U.absolute_scope_name('p_func'), trainable_only=True)
            v_vars = U.scope_vars(U.absolute_scope_name('v_func'), trainable_only=True)
            p_opt = tf.train.AdamOptimizer(actor_lr)
            v_opt = tf.train.AdamOptimizer(critic_lr)

            self.p_optimize = self._clipped_apply(
                p_opt, self.actor_loss, p_vars, self.grad_clip)
            self.v_optimize = self._clipped_apply(
                v_opt, self.critic_loss, v_vars, self.grad_clip)

        self.replay_buffer = ReplayBuffer(1e6)
        self.replay_sample_index = None

    @staticmethod
    def _clipped_apply(optimizer, loss, variables, clip_norm):
        grads_and_vars = optimizer.compute_gradients(loss, var_list=variables)
        valid = [(g, v) for g, v in grads_and_vars if g is not None]
        if not valid:
            raise ValueError('No gradients were produced for MAPPO variables')
        grads, variables = zip(*valid)
        clipped, _ = tf.clip_by_global_norm(grads, clip_norm)
        return optimizer.apply_gradients(zip(clipped, variables))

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
        # train.py applies the same fixed reward divisor to every algorithm.
        # Keep the policy-sampled action here; environment-side feasibility
        # correction is part of the transition and must not corrupt PPO log-probs.
        self.replay_buffer.add(
            np.asarray(obs, dtype=np.float32),
            np.asarray(act, dtype=np.int32),
            float(rew),
            np.asarray(new_obs, dtype=np.float32),
            float(done or terminal))

    def preupdate(self):
        self.replay_sample_index = None

    def update(self, trainers, t):
        sample_size = self.update_interval
        if len(self.replay_buffer) < sample_size or t <= 0 or t % sample_size != 0:
            return None

        lengths = [len(trainer.replay_buffer) for trainer in trainers]
        if min(lengths) < sample_size or len(set(lengths)) != 1:
            raise RuntimeError('MAPPO replay buffers are not synchronized: %r' % lengths)

        sample_index = np.arange(len(self.replay_buffer) - sample_size,
                                 len(self.replay_buffer), dtype=np.int64)
        obs_n = []
        obs_next_n = []
        for trainer in trainers:
            obs, _, _, obs_next, _ = trainer.replay_buffer.sample_index(sample_index)
            obs_n.append(np.asarray(obs, dtype=np.float32))
            obs_next_n.append(np.asarray(obs_next, dtype=np.float32))

        _, act, rew, _, dones = self.replay_buffer.sample_index(sample_index)
        act = np.asarray(act, dtype=np.int32)
        rew = np.asarray(rew, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)

        session = U.get_session()
        feed_v = {self.obs_ph_n[i]: obs_n[i] for i in range(self.n)}
        feed_v_next = {self.obs_ph_n[i]: obs_next_n[i] for i in range(self.n)}
        values = session.run(self.v_value, feed_dict=feed_v)
        next_values = session.run(self.v_value, feed_dict=feed_v_next)

        returns = np.zeros_like(rew, dtype=np.float32)
        advantages = np.zeros_like(rew, dtype=np.float32)
        last_gae = 0.0
        for step in reversed(range(sample_size)):
            nonterminal = 1.0 - dones[step]
            delta = (rew[step]
                     + self.args.gamma * next_values[step] * nonterminal
                     - values[step])
            last_gae = (delta
                        + self.args.gamma * self.gae_lambda
                        * nonterminal * last_gae)
            advantages[step] = last_gae
            returns[step] = last_gae + values[step]

        adv_std = float(advantages.std())
        if adv_std > 1e-8:
            advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)
        else:
            advantages = advantages - advantages.mean()

        old_feed = {
            self.obs_ph_n[self.p_index]: obs_n[self.p_index],
            self.act_ph: act,
        }
        old_logprobs = session.run(self.logprob, feed_dict=old_feed)

        minibatch_size = min(max(1, self.minibatch_size), sample_size)
        actor_losses = []
        critic_losses = []
        kls = []
        clip_fractions = []
        rng = np.random.RandomState(int(t) + 7919 * (self.agent_index + 1))

        stop_early = False
        for _ in range(self.ppo_epochs):
            permutation = rng.permutation(sample_size)
            for start in range(0, sample_size, minibatch_size):
                mb = permutation[start:start + minibatch_size]
                train_feed = {self.obs_ph_n[i]: obs_n[i][mb]
                              for i in range(self.n)}
                train_feed.update({
                    self.act_ph: act[mb],
                    self.adv_ph: advantages[mb],
                    self.ret_ph: returns[mb],
                    self.old_logprob_ph: old_logprobs[mb],
                })

                actor_loss, approx_kl, clip_fraction = session.run(
                    [self.actor_loss, self.approx_kl, self.clip_fraction],
                    feed_dict=train_feed)
                session.run(self.p_optimize, feed_dict=train_feed)
                critic_loss = session.run(self.critic_loss, feed_dict=train_feed)
                session.run(self.v_optimize, feed_dict=train_feed)

                actor_losses.append(float(actor_loss))
                critic_losses.append(float(critic_loss))
                kls.append(float(approx_kl))
                clip_fractions.append(float(clip_fraction))

                if self.target_kl > 0.0 and approx_kl > 1.5 * self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return [
            float(np.mean(actor_losses)),
            float(np.mean(critic_losses)),
            float(np.mean(kls)),
            float(np.mean(clip_fractions)),
        ]
