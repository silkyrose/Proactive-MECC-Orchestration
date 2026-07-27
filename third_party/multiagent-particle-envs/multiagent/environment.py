import gym
from gym import spaces
import numpy as np


class MultiAgentEnv(gym.Env):
    """Five-head MultiDiscrete multi-agent offloading environment."""

    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(self, world, reset_callback=None, reward_callback=None,
                 observation_callback=None, info_callback=None,
                 done_callback=None, shared_viewer=True):
        self.world = world
        self.agents = self.world.policy_agents
        for index, agent in enumerate(self.agents):
            agent.id = index

        self.n = len(self.agents)
        self.reset_callback = reset_callback
        self.reward_callback = reward_callback
        self.observation_callback = observation_callback
        self.info_callback = info_callback
        self.done_callback = done_callback
        self.shared_reward = bool(getattr(world, 'collaborative', False))
        self.time = 0

        self.action_space = []
        self.observation_space = []
        for agent in self.agents:
            action_space = spaces.MultiDiscrete(
                [int(world.agentnumber)] * int(agent._lambda))
            self.action_space.append(action_space)

            obs = self._raw_obs(agent)
            self.observation_space.append(spaces.Box(
                low=-np.inf, high=np.inf,
                shape=obs.shape, dtype=np.float32))

        self.shared_viewer = shared_viewer
        self.viewers = [None] if shared_viewer else [None] * self.n
        self._reset_render()

    def _raw_obs(self, agent):
        if self.observation_callback is None:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(
            self.observation_callback(agent, self.world),
            dtype=np.float32)

    def step(self, action_n):
        if len(action_n) != self.n:
            raise ValueError(
                'Expected %d agent actions, got %d'
                % (self.n, len(action_n)))

        self.agents = self.world.policy_agents
        for index, agent in enumerate(self.agents):
            self._set_action(
                action_n[index], agent, self.action_space[index])

        # The single authoritative distribution/fallback path.
        self.world.step()

        executed_action_n = []
        for origin_agent in self.agents:
            executed = [
                int(job.agentid)
                for job in origin_agent.jobs[:origin_agent._lambda]
            ]
            if len(executed) != int(origin_agent._lambda):
                raise RuntimeError(
                    'Executed destination count mismatch for agent %d'
                    % int(origin_agent.id))
            executed_action_n.append(
                np.asarray(executed, dtype=np.int32))

        # Finalize fallback-corrected performance exactly once.
        if hasattr(self.world.scenario, 'update_world_performance'):
            self.world.scenario.update_world_performance(
                self.world, rebuild_loads=True)
        else:
            for agent in self.agents:
                self.world.scenario.update_agent_performance(
                    agent, self.world)

        obs_n = [self._get_obs(agent) for agent in self.agents]

        self.world.last_reward_components_by_agent = {}
        if getattr(self.world, 'local_credit_reward', False):
            reward_n = [
                float(self._get_reward(agent))
                for agent in self.agents
            ]
        elif self.shared_reward:
            shared = float(self._get_reward(self.agents[0]))
            reward_n = [shared] * self.n
        else:
            reward_n = [
                float(self._get_reward(agent))
                for agent in self.agents
            ]

        done_n = [self._get_done(agent) for agent in self.agents]
        info_n = {
            'n': [self._get_info(agent) for agent in self.agents],
            'executed_action_n': executed_action_n,
        }

        # Preserve finalized state features; clear only slot execution queues.
        for agent in self.agents:
            agent.a_lambda = 0.0
            agent.a_jobs = []

        return obs_n, reward_n, done_n, info_n

    def reset(self):
        self.reset_callback(self.world)
        self._reset_render()
        self.agents = self.world.policy_agents
        return [self._get_obs(agent) for agent in self.agents]

    def _get_info(self, agent):
        if self.info_callback is None:
            return {}
        return self.info_callback(agent, self.world)

    def _get_obs(self, agent):
        # observation_space is fixed at construction time.
        return self._raw_obs(agent)

    def _get_done(self, agent):
        if self.done_callback is None:
            return False
        return bool(self.done_callback(agent, self.world))

    def _get_reward(self, agent):
        if self.reward_callback is None:
            return 0.0
        return float(self.reward_callback(agent, self.world))

    def _set_action(self, action, agent, action_space, time=None):
        del time
        if not isinstance(action_space, spaces.MultiDiscrete):
            raise TypeError('Paper protocol requires MultiDiscrete actions')

        action = np.asarray(action, dtype=np.int32).reshape(-1)
        expected = int(agent._lambda)
        if action.size != expected:
            raise ValueError(
                'Agent %d expected %d heads, got %d'
                % (int(agent.id), expected, action.size))

        nvec = np.asarray(action_space.nvec, dtype=np.int32)
        if np.any(action < 0) or np.any(action >= nvec):
            raise ValueError(
                'Invalid action for agent %d: %r; nvec=%r'
                % (int(agent.id), action.tolist(), nvec.tolist()))

        agent.action.a = action.copy()
        agent.action.u = None
        for index, destination in enumerate(action):
            if index < len(agent.jobs):
                agent.jobs[index].agentid = int(destination)

    def _reset_render(self):
        self.render_geoms = None
        self.render_geoms_xform = None

    def render(self, mode='human'):
        if mode == 'rgb_array':
            return []
        return None


class BatchMultiAgentEnv(gym.Env):
    metadata = {'runtime.vectorized': True}

    def __init__(self, env_batch):
        self.env_batch = env_batch

    @property
    def n(self):
        return int(np.sum([env.n for env in self.env_batch]))

    @property
    def action_space(self):
        return self.env_batch[0].action_space

    @property
    def observation_space(self):
        return self.env_batch[0].observation_space

    def step(self, action_n, time=None):
        del time
        obs_n, reward_n, done_n = [], [], []
        info_n = {'n': []}
        offset = 0
        for env in self.env_batch:
            obs, reward, done, info = env.step(
                action_n[offset:offset + env.n])
            offset += env.n
            obs_n.extend(obs)
            reward_n.extend(reward)
            done_n.extend(done)
            info_n['n'].extend(info.get('n', []))
        return obs_n, reward_n, done_n, info_n

    def reset(self):
        obs_n = []
        for env in self.env_batch:
            obs_n.extend(env.reset())
        return obs_n
