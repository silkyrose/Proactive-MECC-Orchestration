from pathlib import Path
import numpy as np
import pandas as pd

from multiagent.newcore import World, Agent, Job
from multiagent.scenario import BaseScenario


AGENT_COUNT = 6
WORKFLOWS_PER_AGENT = 5
DEFAULT_EDGE_MACHINE_LIMIT = 60
DEFAULT_CLOUD_MACHINE_LIMIT = 200
DEFAULT_EDGE_CAPACITY = 600.0
DEFAULT_EDGE_CAPACITY_CEILING = 1500.0
DEFAULT_CLOUD_CAPACITY = 6000.0


class Scenario(BaseScenario):
    """Trace-driven execution layer with forecast/provisioning inputs from train.py."""

    def make_world(self):
        world = World()
        world.scenario = self
        world.dim_c = 10
        world.collaborative = True
        world.agentnumber = AGENT_COUNT
        world.tasknumber = WORKFLOWS_PER_AGENT
        world.fixed_edge_capacity = DEFAULT_EDGE_CAPACITY
        world.edge_capacity_ceiling = DEFAULT_EDGE_CAPACITY_CEILING
        world.cloud_capacity = DEFAULT_CLOUD_CAPACITY
        world.workflow_phase = 'train'
        world.workflow_episode_index = 0
        world.workflow_seed = 11
        world.period_actual_demand = DEFAULT_EDGE_CAPACITY
        world.workflow_train_start = 0
        world.workflow_train_end = 8000
        world.workflow_eval_start = 8000
        world.workflow_eval_end = 10000
        world.agents = [Agent() for _ in range(world.agentnumber)]

        columns = ['jobname', 'startindex', 'endindex', 'instnum']
        trace_path = Path(__file__).resolve().parents[4] / 'data' / 'processed' / 'MAjobinput.csv'
        if not trace_path.is_file():
            raise FileNotFoundError(
                'Required aggregate workflow input is missing: %s' % trace_path)
        self.df_cache = pd.read_csv(
            trace_path, header=None, names=columns).iloc[:10000].copy()
        if len(self.df_cache) != 10000:
            raise ValueError(
                'Aggregate workflow input must contain at least 10,000 rows')
        training_instances = pd.to_numeric(
            self.df_cache.iloc[:8000]['instnum'], errors='coerce').dropna()
        self.instance_cap = float(np.quantile(training_instances, 0.99))
        self.instance_scale = 0.25

        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.id = i
            agent.silent = True
            agent.is_cloud = (i == AGENT_COUNT - 1)
            # These are identical physical limits for every method and seed.
            agent.machinenum = (DEFAULT_CLOUD_MACHINE_LIMIT if agent.is_cloud
                                else DEFAULT_EDGE_MACHINE_LIMIT)

        self.reset_world(world)
        return world

    def reset_world(self, world):
        world.jobindex = 0
        world.instnum = 0
        world.jobs = []

        phase = getattr(world, 'workflow_phase', 'train')
        if phase == 'eval':
            range_start = int(getattr(world, 'workflow_eval_start', 8000))
            range_end = int(getattr(world, 'workflow_eval_end', 10000))
        else:
            range_start = int(getattr(world, 'workflow_train_start', 0))
            range_end = int(getattr(world, 'workflow_train_end', 8000))
        range_end = min(range_end, len(self.df_cache))
        records_per_episode = len(world.agents) * WORKFLOWS_PER_AGENT
        available = max(range_end - range_start, records_per_episode)
        episode_index = int(getattr(world, 'workflow_episode_index', 0))
        offset_span = max(available - records_per_episode + 1, 1)
        basic_index = range_start + (episode_index * records_per_episode) % offset_span
        world.workflow_episode_index = episode_index + 1
        phase_offset = 1000000 if phase == 'eval' else 0
        deadline_rng = np.random.RandomState(
            int(getattr(world, 'workflow_seed', 11)) + phase_offset + episode_index
        )
        period_actual_demand = float(getattr(
            world, 'period_actual_demand', DEFAULT_EDGE_CAPACITY
        ))
        if not np.isfinite(period_actual_demand) or period_actual_demand <= 0.0:
            raise ValueError('period_actual_demand must be finite and positive')

        for agent in world.agents:
            agent.jobs = []
            agent.a_jobs = []
            agent.a_lambda = 0.0

            for j in range(WORKFLOWS_PER_AGENT):
                if basic_index + j >= len(self.df_cache):
                    break
                row = self.df_cache.iloc[basic_index + j]
                job = Job()
                job.name = 'agent %d task %d' % (agent.id, j)
                job.raw_instnum = float(row['instnum'])
                job.instnum = float(max(1.0, np.rint(
                    min(job.raw_instnum, self.instance_cap) * self.instance_scale)))
                job.trace_record_index = int(basic_index + j)
                job.trace_startindex = int(row['startindex']) if 'startindex' in row else -1
                job.trace_endindex = int(row['endindex']) if 'endindex' in row else -1
                job.deadline = deadline_rng.uniform(1.0, 3.0)  # milliseconds
                job.agentid = agent.id
                job.o_agentid = agent.id
                agent.jobs.append(job)
                world.jobs.append(job)
                agent.a_lambda += job.instnum

            basic_index += WORKFLOWS_PER_AGENT
            # Preserve the five trace-derived workflow proportions while
            # aligning execution demand with the same macro period used by
            # the provisioning input. Forecast values never enter this step.
            agent.base_trace_lambda = float(agent.a_lambda)
            scale = period_actual_demand / max(agent.base_trace_lambda, 1e-12)
            for job in agent.jobs:
                job.base_instnum = float(job.instnum)
                job.instnum = float(job.instnum * scale)
            agent.a_lambda = float(sum(job.instnum for job in agent.jobs))
            agent.state.c = np.zeros(world.dim_c)
            agent.cpu = 96.0 * agent.machinenum
            agent.memory = 100.0 * agent.machinenum
            agent.spectrum = 10.0 * agent.machinenum
            agent.forecast_load = getattr(agent, 'forecast_load', 0.0)
            agent.mc_suggested_u = getattr(agent, 'mc_suggested_u', 0.0)
            agent.forecast_capacity = getattr(agent, 'forecast_capacity', DEFAULT_EDGE_CAPACITY)
            self.update_agent_performance(agent, world)

    def _active_capacity(self, agent, world):
        if agent.is_cloud:
            return float(getattr(world, 'cloud_capacity', DEFAULT_CLOUD_CAPACITY))

        fixed = float(getattr(world, 'fixed_edge_capacity', DEFAULT_EDGE_CAPACITY))
        ceiling = float(getattr(world, 'edge_capacity_ceiling', DEFAULT_EDGE_CAPACITY_CEILING))
        policy = getattr(world, 'provisioning_policy', 'fixed')
        if policy == 'mc':
            capacity = float(getattr(agent, 'mc_suggested_u', fixed))
        elif policy == 'forecast':
            capacity = float(getattr(agent, 'forecast_capacity', fixed))
        else:
            capacity = fixed
        return float(np.clip(capacity, 1.0, ceiling))

    def update_agent_performance(self, agent, world):
        # u is a total effective-capacity parameter in trace instances per slot.
        agent.u = self._active_capacity(agent, world)
        arrival = max(float(getattr(agent, 'a_lambda', 0.0)), 0.0)
        rho = arrival / max(agent.u, 1.0)

        # Lightweight piecewise delay proxy used for every reported latency.
        if rho < 0.95:
            compute_delay = 0.0012 + 0.0040 * rho / max(1.0 - rho, 1e-6)
        else:
            compute_delay = 0.0400 + 0.0200 * (rho - 0.95)
        network_delay = 0.0080 if agent.is_cloud else 0.0008
        agent.latency = network_delay + compute_delay  # seconds
        agent.load_ratio = rho
        agent.lu = rho
        agent.lu_s = rho

        penalties = []
        misses = 0
        evaluated_jobs = getattr(agent, 'a_jobs', [])
        for job in evaluated_jobs:
            job.completion_time = agent.latency * 1000.0
            tardiness = max(0.0, job.completion_time - job.deadline)
            penalties.append(0.5 * tardiness / 1000.0)
            misses += int(tardiness > 0.0)
        agent.tardiness_penalty = float(np.mean(penalties)) if penalties else 0.0
        agent.deadline_misses = misses
        agent.deadline_total = len(evaluated_jobs)

    def reward(self, agent, world):
        # Fixed and disclosed reward-shaping constants.
        c1 = 3500.0 / (len(world.agents) * 25.0)
        c2 = 1.0
        omega = 0.6
        load_weight = 10.0

        max_latency = max(a.latency for a in world.agents)
        total_capacity = max(sum(a.u for a in world.agents), 1.0)
        d1 = max_latency / total_capacity
        for item in world.agents:
            item.d1 = d1

        # Unit normalizations are fixed, not tuned per algorithm.
        d1_term = d1 * 1e6
        latency_term = max_latency * 1000.0
        overload = max(max(a.load_ratio - 1.0, 0.0) for a in world.agents)
        load_penalty = load_weight * overload
        tardiness = max(getattr(a, 'tardiness_penalty', 0.0) for a in world.agents)
        return c1 - c2 * (omega * d1_term + (1.0 - omega) * latency_term) - load_penalty - tardiness

    def observation(self, agent, world):
        self.update_agent_performance(agent, world)
        self_feat = [
            agent.load_ratio,
            agent.latency,
            1.0 if agent.load_ratio >= 1.0 else 0.0,
            1.0 if agent.is_cloud else 0.0,
        ]
        job_feat = [sum(j.instnum for j in agent.jobs), float(len(agent.jobs))]

        forecast_feature = 0.0
        capacity_feature = 0.0
        if not getattr(world, 'no_forecast', False):
            forecast_feature = np.clip(getattr(agent, 'forecast_load', 0.0) / 1000.0, 0.0, 2.0)
        if not getattr(world, 'no_mc', False) and not agent.is_cloud:
            fixed = float(getattr(world, 'fixed_edge_capacity', DEFAULT_EDGE_CAPACITY))
            ceiling = float(getattr(world, 'edge_capacity_ceiling', DEFAULT_EDGE_CAPACITY_CEILING))
            capacity_feature = np.clip((agent.u - fixed) / max(ceiling, 1.0), -1.0, 1.0)
        extra_feat = [forecast_feature, capacity_feature]

        comm = []
        for other in world.agents:
            if other is agent:
                continue
            self.update_agent_performance(other, world)
            comm.extend([other.load_ratio, other.latency])
        return np.asarray(self_feat + extra_feat + job_feat + comm, dtype=np.float32)

    def info(self, agent, world):
        return {
            'latency': float(getattr(agent, 'latency', 0.0)),
            'load': float(getattr(agent, 'load_ratio', 0.0)),
            'a_lambda': float(getattr(agent, 'a_lambda', 0.0)),
            'period_actual_demand': float(getattr(
                world, 'period_actual_demand', 0.0)),
            'base_trace_lambda': float(getattr(agent, 'base_trace_lambda', 0.0)),
            'raw_u': float(getattr(agent, 'u', 0.0)),
            'capacity_ceiling': float(getattr(world, 'cloud_capacity', DEFAULT_CLOUD_CAPACITY)
                                      if agent.is_cloud else
                                      getattr(world, 'edge_capacity_ceiling', DEFAULT_EDGE_CAPACITY_CEILING)),
            'tardiness': float(getattr(agent, 'tardiness_penalty', 0.0)),
            'deadline_misses': int(getattr(agent, 'deadline_misses', 0)),
            'deadline_total': int(getattr(agent, 'deadline_total', 0)),
        }
