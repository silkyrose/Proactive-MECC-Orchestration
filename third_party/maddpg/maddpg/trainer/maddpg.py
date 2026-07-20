import numpy as np
import random
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import maddpg.common.tf_util as U

from maddpg.common.distributions import make_pdtype
from maddpg import AgentTrainer
from maddpg.trainer.replay_buffer import ReplayBuffer


def discount_with_dones(rewards, dones, gamma):
    discounted = []
    r = 0
    for reward, done in zip(rewards[::-1], dones[::-1]):
        r = reward + gamma*r
        r = r*(1.-done)
        discounted.append(r)
    return discounted[::-1]

def make_update_exp(vals, target_vals):
    polyak = 1.0 - 1e-3
    expression = []
    for var, var_target in zip(sorted(vals, key=lambda v: v.name), sorted(target_vals, key=lambda v: v.name)):
        expression.append(var_target.assign(polyak * var_target + (1.0-polyak) * var))
    expression = tf.group(*expression)
    return U.function([], [], updates=[expression])

def _action_features(pdtype, action):
    """Use a non-ordinal one-hot representation inside every critic."""
    if hasattr(pdtype, 'ncats'):
        columns = tf.unstack(tf.cast(action, tf.int32), axis=-1)
        one_hots = [tf.one_hot(column, int(ncat), dtype=tf.float32)
                    for column, ncat in zip(columns, pdtype.ncats)]
        return tf.concat(one_hots, axis=-1)
    return tf.cast(action, tf.float32)

#p_train主要为了建立actor p_func生成actor,  q_func生成Q critic
# p_func 和 q_func都是由model: mple_model 传进来的，都是生成一个网络
def p_train(make_obs_ph_n, act_space_n, p_index, p_func, q_func, optimizer, grad_norm_clipping=None, local_q_func=False, num_units=64, scope="trainer", reuse=None, lr_ph=None):
    with tf.variable_scope(scope, reuse=reuse):
        # create distribtuions
        act_pdtype_n = [make_pdtype(act_space) for act_space in act_space_n]
        # set up placeholders
        obs_ph_n = make_obs_ph_n
        act_ph_n = [act_pdtype_n[i].sample_placeholder([None], name="action"+str(i)) for i in range(len(act_space_n))]

        p_input = obs_ph_n[p_index]
        # 用当前的agent的obs调用p_func生成actor，p是一个输出层的tensor，
        # 根据输出的分布采样得到动作act_sample（wrap parameters in distribution）
        p = p_func(p_input, int(act_pdtype_n[p_index].param_shape()[0]), scope="p_func", num_units=num_units)
        p_func_vars = U.scope_vars(U.absolute_scope_name("p_func"))

        # wrap parameters in distribution
        act_pd = act_pdtype_n[p_index].pdfromflat(p)
        act_sample = act_pd.sample()

        p_reg = tf.reduce_mean(tf.square(act_pd.flatparam()))

        act_input_n = [_action_features(pdtype, action)
                       for pdtype, action in zip(act_pdtype_n, act_ph_n)]
        # Hard indices are executed; the actor receives gradients through a
        # straight-through Gumbel-softmax one-hot relaxation.
        if hasattr(act_pd, 'sample_straight_through'):
            act_input_n[p_index] = act_pd.sample_straight_through(temperature=1.0)
        else:
            act_input_n[p_index] = tf.cast(act_pd.sample(), tf.float32)

        # print("p_train begin concat")
        i = 0
        for obs_ph in obs_ph_n:
            a, b = obs_ph.shape
            if i == 0:
                q_input = obs_ph
            else:
                q_input = tf.concat([q_input, obs_ph], 1)
            i += 1

        for act_input in act_input_n:
            q_input = tf.concat([q_input, act_input], 1)

        # q_input = tf.concat(obs_ph_n + act_input_n, 1)
        if local_q_func:
            # 🌟 修改 1：强制转换动作类型，防止 SADDPG 报错
            q_input = tf.concat([obs_ph_n[p_index], tf.cast(act_input_n[p_index], tf.float32)], 1)
        # generat Q critic q是输出层的tensor, 其实就是q value，取负值就是loss
        q = q_func(q_input, 1, scope="q_func", reuse=True, num_units=num_units)[:,0]
        pg_loss = -tf.reduce_mean(q)

        loss = pg_loss + p_reg * 1e-3

        optimize_expr = U.minimize_and_clip(optimizer, loss, p_func_vars, grad_norm_clipping)

        # 【修改点】：如果传入了 lr_ph，需要将其加入inputs列表
        inputs = obs_ph_n + act_ph_n
        if lr_ph is not None:
            inputs.append(lr_ph)

        # Create callable functions
        # 这里是把一个train训练函数赋值给critic 并立即执行
        train = U.function(inputs=inputs, outputs=loss, updates=[optimize_expr])
        # act函数立即执行
        act = U.function(inputs=[obs_ph_n[p_index]], outputs=act_sample)
        p_values = U.function([obs_ph_n[p_index]], p)
        mode_act = U.function(inputs=[obs_ph_n[p_index]], outputs=act_pd.mode())

        # target network
        target_p = p_func(p_input, int(act_pdtype_n[p_index].param_shape()[0]), scope="target_p_func", num_units=num_units)
        target_p_func_vars = U.scope_vars(U.absolute_scope_name("target_p_func"))
        #更新actor target网络 （更新actor）
        update_target_p = make_update_exp(p_func_vars, target_p_func_vars)

        target_act_sample = act_pdtype_n[p_index].pdfromflat(target_p).sample()
        target_act = U.function(inputs=[obs_ph_n[p_index]], outputs=target_act_sample)

        return act, train, update_target_p, {'p_values': p_values, 'target_act': target_act, 'mode_act': mode_act}

def q_train(make_obs_ph_n, act_space_n, q_index, q_func, optimizer, grad_norm_clipping=None, local_q_func=False, scope="trainer", reuse=None, num_units=64, lr_ph=None):
    with tf.variable_scope(scope, reuse=reuse):
        # create distribtuions
        act_pdtype_n = [make_pdtype(act_space) for act_space in act_space_n]
        # set up placeholders
        obs_ph_n = make_obs_ph_n
        act_ph_n = [act_pdtype_n[i].sample_placeholder([None], name="action"+str(i)) for i in range(len(act_space_n))]
        target_ph = tf.placeholder(tf.float32, [None], name="target")

        # print("begin concat")
        i = 0
        for obs_ph in obs_ph_n:
            a,b = obs_ph.shape
            if i==0:
                q_input = obs_ph
            else:
                q_input = tf.concat([q_input,obs_ph],1)
            i+=1

        act_input_n = [_action_features(pdtype, action)
                       for pdtype, action in zip(act_pdtype_n, act_ph_n)]
        for act_input in act_input_n:
            q_input = tf.concat([q_input, act_input], 1)

        # q_input = tf.concat(obs_ph_n + act_ph_n, 1)
        if local_q_func:
            # 🌟 修改 2：提前防御，将 Critic 的动作也强转
            q_input = tf.concat([obs_ph_n[q_index], act_input_n[q_index]], 1)
        q = q_func(q_input, 1, scope="q_func", num_units=num_units)[:,0] #generate the critic??
        q_func_vars = U.scope_vars(U.absolute_scope_name("q_func"))

        # 恢复为标准的 MSE (MADDPG 底层自带 grad_norm_clipping=0.5，绝对安全)
        q_loss = tf.reduce_mean(tf.square(q - target_ph))

        # 恢复原本的正则化
        q_reg = tf.reduce_mean(tf.square(q))
        loss = q_loss + 1e-3 * q_reg


        optimize_expr = U.minimize_and_clip(optimizer, loss, q_func_vars, grad_norm_clipping)

        # 【修改点】：如果传入了 lr_ph，需要将其加入inputs列表
        inputs = obs_ph_n + act_ph_n + [target_ph]
        if lr_ph is not None:
            inputs.append(lr_ph)

        # Create callable functions
        train = U.function(inputs=inputs, outputs=loss, updates=[optimize_expr]) #generate the critic
        q_values = U.function(obs_ph_n + act_ph_n, q)

        # target network
        target_q = q_func(q_input, 1, scope="target_q_func", num_units=num_units)[:,0]
        target_q_func_vars = U.scope_vars(U.absolute_scope_name("target_q_func"))
        # target critic network
        update_target_q = make_update_exp(q_func_vars, target_q_func_vars)

        target_q_values = U.function(obs_ph_n + act_ph_n, target_q)

        return train, update_target_q, {'q_values': q_values, 'target_q_values': target_q_values}

class MADDPGAgentTrainer(AgentTrainer):
    def __init__(self, name, model, obs_shape_n, act_space_n, agent_index, args, local_q_func=False):
        self.name = name
        self.n = len(obs_shape_n)
        self.agent_index = agent_index
        self.args = args
        obs_ph_n = []
        for i in range(self.n):
            obs_ph_n.append(U.BatchInput(obs_shape_n[i], name="observation" + str(i)).get())

        # 1. 创建学习率占位符
        self.lr_ph = tf.placeholder(tf.float32, shape=[], name="learning_rate")

        # 2. 使用占位符创建唯一的优化器
        optimizer = tf.train.AdamOptimizer(learning_rate=self.lr_ph)

        # Create all the functions necessary to train the model
        self.q_train, self.q_update, self.q_debug = q_train(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            q_index=agent_index,
            q_func=model,
            optimizer=optimizer,  # 【修正】：传入上面创建的 optimizer
            grad_norm_clipping=0.5,
            local_q_func=local_q_func,
            num_units=args.num_units,
            lr_ph=self.lr_ph  # 传入占位符
        )

        self.act, self.p_train, self.p_update, self.p_debug = p_train(
            scope=self.name,
            make_obs_ph_n=obs_ph_n,
            act_space_n=act_space_n,
            p_index=agent_index,
            p_func=model,
            q_func=model,
            optimizer=optimizer,  # 【修正】：传入上面创建的 optimizer
            grad_norm_clipping=0.5,
            local_q_func=local_q_func,
            num_units=args.num_units,
            lr_ph=self.lr_ph  # 传入占位符
        )

        # Create experience buffer
        self.replay_buffer = ReplayBuffer(1e6)
        # 修复：将门槛降至 batch_size，只要经验池里够抽一次 batch，就开始训练
        self.max_replay_buffer_len = args.batch_size
        self.replay_sample_index = None

    def action(self, obs):
        # print("entering maddpg agent trainer action")
        return self.act(obs[None])[0]

    def deterministic_action(self, obs):
        return self.p_debug['mode_act'](obs[None])[0]

    def experience(self, obs, act, rew, new_obs, done, terminal):
        # Store transition in the replay buffer.
        self.replay_buffer.add(obs, act, rew, new_obs, float(done))

    def preupdate(self):
        self.replay_sample_index = None

    def update(self, agents, t, learning_rate=None):
        if len(self.replay_buffer) < self.max_replay_buffer_len:  # replay buffer is not large enough
            return
        if not t % 100 == 0:  # only update every 100 steps
            return

        # 【修正】：如果未传入 lr，使用默认的 args.lr
        if learning_rate is None:
            learning_rate = self.args.lr

        self.replay_sample_index = self.replay_buffer.make_index(self.args.batch_size)
        # collect replay sample from all agents
        obs_n = []
        obs_next_n = []
        act_n = []
        index = self.replay_sample_index
        for i in range(self.n):
            obs, act, rew, obs_next, done = agents[i].replay_buffer.sample_index(index)
            obs_n.append(obs)
            obs_next_n.append(obs_next)
            act_n.append(act)
        obs, act, rew, obs_next, done = self.replay_buffer.sample_index(index)

        # train q network
        num_sample = 1
        target_q = 0.0
        for i in range(num_sample):
            target_act_next_n = [agents[i].p_debug['target_act'](obs_next_n[i]) for i in range(self.n)]
            target_q_next = self.q_debug['target_q_values'](*(obs_next_n + target_act_next_n))
            target_q += rew + self.args.gamma * (1.0 - done) * target_q_next
        target_q /= num_sample

        # 传入 learning_rate
        q_loss = self.q_train(*(obs_n + act_n + [target_q, learning_rate]))

        # train p network
        p_loss = self.p_train(*(obs_n + act_n + [learning_rate]))

        self.p_update()
        self.q_update()

        return [q_loss, p_loss, np.mean(target_q), np.mean(rew), np.mean(target_q_next), np.std(target_q)]