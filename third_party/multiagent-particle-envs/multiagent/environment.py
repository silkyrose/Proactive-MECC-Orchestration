import gym
from gym import spaces
from gym.envs.registration import EnvSpec
import numpy as np
from multiagent.multi_discrete import MultiDiscrete
import multiagent.utils
import tensorflow as tf
import itertools
agentnum = 6
# environment for all agents in the multiagent world
# currently code assumes that no agents will be created/destroyed at runtime!
class MultiAgentEnv(gym.Env):
    metadata = {
        'render.modes' : ['human', 'rgb_array']
    }

    def __init__(self, world, reset_callback=None, reward_callback=None,
                 observation_callback=None, info_callback=None,
                 done_callback=None, shared_viewer=True):

        self.world = world
        self.agents = self.world.policy_agents
        for i, agent in enumerate(self.agents):
            agent.id = i
        # set required vectorized gym env property
        self.n = len(world.policy_agents)
        # scenario callbacks
        self.reset_callback = reset_callback
        self.reward_callback = reward_callback
        self.observation_callback = observation_callback
        self.info_callback = info_callback
        self.done_callback = done_callback
        # environment parameters
        self.discrete_action_space = True
        # if true, action is a number 0...N, otherwise action is a one-shot N-dimensional vector
        self.discrete_action_input = False
        # if true, even the action is continuous, action will be performed discretely
        self.force_discrete_action = world.discrete_action if hasattr(world, 'discrete_action') else False
        # if true, every agent has the same reward
        self.shared_reward = world.collaborative if hasattr(world, 'collaborative') else False
        self.time = 0

        # configure spaces
        self.action_space = []
        self.observation_space = []
        for agent in self.agents:
            total_action_space = []
            # physical action space
            if self.discrete_action_space:
                dim = world.agentnumber
                a = []
                print(agent._lambda)
                for i in range(agent._lambda):
                    # a = a+[dim]
                    a.append(dim)
                # 假设 u 是从 0 到 agent.machinenum 的整数
                # 动作维度大小就是 machinenum + 1 (例如 5台机器，就有 0,1,2,3,4,5 共6种选择)
                u_dim = agent.machinenum + 1
                a.append(u_dim)

                action_space = spaces.MultiDiscrete(a)

                total_action_space.append(action_space)

            elif not agent.silent:

                action_space = spaces.Box(low=0.0, high=1.0, shape=(world.tasknumber+world.dim_c,), dtype=np.bool)
                total_action_space.append(action_space)

            # total action space
            if len(total_action_space) > 1:
                print("total_action_space:", len(total_action_space))
                # all action spaces are discrete, so simplify to MultiDiscrete action space
                if all([isinstance(act_space, spaces.MultiDiscrete) for act_space in total_action_space]):
                    for act_space in total_action_space:
                        self.action_space.append(act_space)
                else:
                    act_space = spaces.Tuple(total_action_space)
                    self.action_space.append(act_space)
            else:
                self.action_space.append(total_action_space[0])
            # observation space
            obs_dim = len(observation_callback(agent, self.world))
            # print("forget for long time")
            # print(obs_dim)
            self.observation_space.append(spaces.Box(low=-np.inf, high=+np.inf, shape=(obs_dim,), dtype=np.float32))
            # agent.action.c = np.zeros(self.world.dim_c)

        # rendering
        self.shared_viewer = shared_viewer
        if self.shared_viewer:
            self.viewers = [None]
        else:
            self.viewers = [None] * self.n
        self._reset_render()


    def step(self, action_n):
        obs_n = []
        reward_n = []
        done_n = []
        info_n = {'n': []}
        # print("env step")
        self.agents = self.world.policy_agents
        # set action for each agent

        for i, agent in enumerate(self.agents):
            # print("origin action:", action_n[i])
            self._set_action(action_n[i], agent, self.action_space[i])

        action_l = list(itertools.chain.from_iterable(action_n))
        # 为所有agent更新实际动作形成的lambda
        x = []
        for i, agent in enumerate(self.agents):
            x.extend(agent.action.a)
        # print("action is:",x)
        for i, agent in enumerate(self.agents):
            for j, action in enumerate(x):
                if agent.id == action:
                    #每访问过一个episode，world.jobs的排序就乱了
                    agent.a_jobs.append(self.world.jobs[j])
                    # === 【修复 1】：必须把任务的负载量加给该智能体！ ===
                    agent.a_lambda += self.world.jobs[j].instnum

        # advance world state 生成新状态
        self.world.step()
        # record observation for each agent 为每个agent记录观察
        self.world.instnum = 0
        #正确逻辑：先全部算完，再统一重置 一个循环确实更简洁，但在多智能体强化学习（MARL）的逻辑中，这样做会导致严重的“信息错位”
        for agent in self.agents:
            # 1. 统一更新所有人的性能（基于完整的 a_lambda）
            self.world.scenario.update_agent_performance(agent, self.world)

        # 2. 统一采集所有人的数据
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
            reward_n.append(self._get_reward(agent))
            done_n.append(self._get_done(agent))
            info_n['n'].append(self._get_info(agent))

        # 3. 【重点】所有数据采集完成后，在独立的循环里重置
        for agent in self.agents:
            agent.a_lambda = 0
            agent.a_jobs = []


        # e = max(reward_n) / self.world.instnum
        if self.shared_reward:
            mean_reward = np.mean(reward_n)
            reward_n = [mean_reward] * self.n

        # print("333333 the reward and our goal average service time is", reward_n)
        # print("result is:",e)
        return obs_n, reward_n, done_n, info_n

    def reset(self):
    # reset world
    #     print("env reset")
        self.reset_callback(self.world)
        # reset renderer
        self._reset_render()
        # record observations for each agent
        obs_n = []
        self.agents = self.world.policy_agents
        for agent in self.agents:
            obs_n.append(self._get_obs(agent))
        return obs_n

    # get info used for benchmarking
    def _get_info(self, agent):
        if self.info_callback is None:
            return {}
        return self.info_callback(agent, self.world)

    # get observation for a particular agent
    def _get_obs(self, agent):
        if self.observation_callback is None:
            return np.zeros(0)
        else:
            obs = self.observation_callback(agent, self.world)
            obs_dim = len(obs)
            self.observation_space.append(spaces.Box(low=-np.inf, high=+np.inf, shape=(obs_dim,), dtype=np.float32))
            return obs

    # get dones for a particular agent
    # unused right now -- agents are allowed to go beyond the viewing screen
    def _get_done(self, agent):
        if self.done_callback is None:
            return False
        return self.done_callback(agent, self.world)

    # get reward for a particular agent
    def _get_reward(self, agent):
        if self.reward_callback is None:
            return 0.0
        return self.reward_callback(agent, self.world)

    # set env action for a particular agent
    # 这里应该是分布式的actor，每个actor对每个agent做出指导，确定agent的动作
    def _set_action(self, action, agent, action_space, time=None):
        agent.action.a = np.zeros(agent._lambda)
        agent.action.u = 0.0

        # process action
        if isinstance(action_space, spaces.MultiDiscrete):
            # 1. 卸载动作 (Offloading)
            offloading_actions = action[:agent._lambda]
            agent.action.a = offloading_actions

            # 2. 资源动作 (Provisioning)
            u_action_idx = action[-1]  # 这是一个整数，比如 0, 1, 2... 10

            # === 【修复 2】：将其归一化到 [-1, 1] 区间，交给 newcore.py 去正确还原 ===
            if agent.machinenum > 0:
                agent.action.u = (float(u_action_idx) / float(agent.machinenum)) * 2.0 - 1.0
            else:
                agent.action.u = 0.0

            # agent.action.u = float(u_action_idx) * 500.0  <-- 把这行旧代码删掉！

            # 打印一下，确认这个函数真的被调用了 (调试完后可删除)
            # print(f"Action Set: Idx={u_action_idx}, Resulting U={agent.action.u}")

            # 更新 Job 目标
            for i in range(len(agent.action.a)):
                if i < len(agent.jobs):
                    agent.jobs[i].agentid = agent.action.a[i]
    # reset rendering assets
    def _reset_render(self):
        self.render_geoms = None
        self.render_geoms_xform = None

    # render environment
    def render(self, mode='human'):
        if mode == 'human':
            alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            message = ''
            for agent in self.world.agents:
                comm = []
                for other in self.world.agents:
                    if other is agent: continue
                    if np.all(other.state.c == 0):
                        word = '_'
                    else:
                        word = alphabet[np.argmax(other.state.c)]
                    message += (other.name + ' to ' + agent.name + ': ' + word + '   ')
            print(message)

        for i in range(len(self.viewers)):
            # create viewers (if necessary)
            if self.viewers[i] is None:
                # import rendering only if we need it (and don't import for headless machines)
                #from gym.envs.classic_control import rendering
                from multiagent import rendering
                self.viewers[i] = rendering.Viewer(700,700)

        # create rendering geometry
        if self.render_geoms is None:
            # import rendering only if we need it (and don't import for headless machines)
            #from gym.envs.classic_control import rendering
            from multiagent import rendering
            self.render_geoms = []
            self.render_geoms_xform = []
            for entity in self.world.entities:
                geom = rendering.make_circle(entity.cpu)
                xform = rendering.Transform()
                if 'agent' in entity.name:
                    geom.set_color(*entity.cache, alpha=0.5)
                else:
                    geom.set_color(*entity.cache)
                geom.add_attr(xform)
                self.render_geoms.append(geom)
                self.render_geoms_xform.append(xform)

            # add geoms to viewer
            for viewer in self.viewers:
                viewer.geoms = []
                for geom in self.render_geoms:
                    viewer.add_geom(geom)

        results = []
        for i in range(len(self.viewers)):
            from multiagent import rendering
            # update bounds to center around agent
            cam_range = 1
            if self.shared_viewer:
                pos = np.zeros(self.world.dim_p)
            else:
                pos = self.agents[i].state.p_pos
            self.viewers[i].set_bounds(pos[0]-cam_range,pos[0]+cam_range,pos[1]-cam_range,pos[1]+cam_range)
            # update geometry positions
            for e, entity in enumerate(self.world.entities):
                self.render_geoms_xform[e].set_translation(*entity.state.p_pos)
            # render to display or array
            results.append(self.viewers[i].render(return_rgb_array = mode=='rgb_array'))

        return results

    # create receptor field locations in local coordinate frame
    def _make_receptor_locations(self, agent):
        receptor_type = 'polar'
        range_min = 0.05 * 2.0
        range_max = 1.00
        dx = []
        # circular receptive field
        if receptor_type == 'polar':
            for angle in np.linspace(-np.pi, +np.pi, 8, endpoint=False):
                for distance in np.linspace(range_min, range_max, 3):
                    dx.append(distance * np.array([np.cos(angle), np.sin(angle)]))
            # add origin
            dx.append(np.array([0.0, 0.0]))
        # grid receptive field
        if receptor_type == 'grid':
            for x in np.linspace(-range_max, +range_max, 5):
                for y in np.linspace(-range_max, +range_max, 5):
                    dx.append(np.array([x,y]))
        return dx


# vectorized wrapper for a batch of multi-agent environments
# assumes all environments have the same observation and action space
class BatchMultiAgentEnv(gym.Env):
    metadata = {
        'runtime.vectorized': True,
        'render.modes' : ['human', 'rgb_array']
    }

    def __init__(self, env_batch):
        self.env_batch = env_batch

    @property
    def n(self):
        return np.sum([env.n for env in self.env_batch])

    @property
    def action_space(self):
        return self.env_batch[0].action_space

    @property
    def observation_space(self):
        return self.env_batch[0].observation_space

    def step(self, action_n, time):
        obs_n = []
        reward_n = []
        done_n = []
        info_n = {'n': []}
        i = 0
        for env in self.env_batch:
            obs, reward, done, _ = env.step(action_n[i:(i+env.n)], time)
            i += env.n
            obs_n += obs
            # reward = [r / len(self.env_batch) for r in reward]
            reward_n += reward
            done_n += done
        return obs_n, reward_n, done_n, info_n

    def reset(self):
        obs_n = []
        for env in self.env_batch:
            obs_n += env.reset()
        return obs_n

    # render environment
    def render(self, mode='human', close=True):
        results_n = []
        for env in self.env_batch:
            results_n += env.render(mode, close)
        return results_n
