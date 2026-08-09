from pathlib import Path
import os
import numpy as np
import pandas as pd
from multiagent.newcore import Agent, Job, World
from multiagent.scenario import BaseScenario

AGENT_COUNT = 6
WORKFLOWS_PER_AGENT = 5
DEFAULT_EDGE_MACHINE_LIMIT = 60
DEFAULT_CLOUD_MACHINE_LIMIT = 200
DEFAULT_EDGE_CAPACITY = 800.0
DEFAULT_EDGE_CAPACITY_CEILING = 1500.0
DEFAULT_CLOUD_CAPACITY = 6000.0


def _resolve_trace_path():
    explicit = os.environ.get(
        'MECC_TRACE_INPUT', '').strip()
    if explicit:
        resolved = Path(
            explicit).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                'Explicit MECC_TRACE_INPUT was not found: %s'
                % resolved)
        return resolved

    here = Path(__file__).resolve()
    candidates = []
    for parent in here.parents:
        candidates.extend([
            parent / 'data' / 'MAjobinput.csv',
            parent / 'data' / 'processed' / 'MAjobinput.csv',
        ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        'Required aggregate workflow input was not found. Expected '
        'data/MAjobinput.csv or data/processed/MAjobinput.csv in a project parent.'
    )


def _seeded_deadline_ms(run_seed, trace_record_index):
    seed = (int(run_seed) * 1000003 + int(trace_record_index) * 9176 + 12345)
    seed &= 0x7FFFFFFF
    rng = np.random.RandomState(seed)
    return float(rng.uniform(1.0, 3.0))


class Scenario(BaseScenario):

    def make_world(self):
        world = World()
        world.scenario = self
        world.dim_c = 10
        # 精准归因奖励：environment.py 必须逐 Agent 返回独立 reward。
        world.collaborative = False
        world.local_credit_reward = True
        world.agentnumber = AGENT_COUNT
        world.tasknumber = WORKFLOWS_PER_AGENT
        world.fixed_edge_capacity = DEFAULT_EDGE_CAPACITY
        world.edge_capacity_ceiling = DEFAULT_EDGE_CAPACITY_CEILING
        world.cloud_capacity = DEFAULT_CLOUD_CAPACITY
        world.provisioning_policy = 'fixed'
        world.provisioning_switch_weight = 0.0
        world.provisioning_change_weight = 0.0
        world.no_forecast = True
        world.no_mc = True
        world.forecast_feature_min = 0.0
        world.forecast_feature_max = 1.0
        world.random_seed = 0

        # Strict-concurrent collision-awareness state.
        # This state is updated only after a simultaneous joint action has
        # completed, so an actor never sees another actor's current-slot action.
        world.contention_ema_alpha = 0.5
        world.fallback_slot_index = 0

        world.workflow_phase = 'train'
        # One workflow batch is consumed by every environment decision slot.
        # The legacy episode-named cursor remains a synchronized compatibility
        # alias for the seeded fallback implementation.
        world.workflow_batch_index = 0
        world.workflow_episode_index = 0
        world.current_workflow_batch_index = -1
        world.current_workflow_record_indices = []
        world.workflow_train_start = 0
        world.workflow_train_end = 8000
        world.workflow_eval_start = 8000
        world.workflow_eval_end = 10000
        world.agents = [Agent() for _ in range(world.agentnumber)]

        columns = ['jobname', 'startindex', 'endindex', 'instnum']
        trace_path = _resolve_trace_path()
        self.trace_path = trace_path
        world.trace_input = str(
            trace_path)
        self.df_cache = pd.read_csv(
            trace_path, header=None, names=columns).iloc[:10000].copy()
        if len(self.df_cache) != 10000:
            raise ValueError(
                'Aggregate workflow input must contain at least 10,000 rows')

        training_instances = pd.to_numeric(
            self.df_cache.iloc[:8000]['instnum'], errors='coerce').dropna()
        if training_instances.empty:
            raise ValueError('No valid training instance counts were found')
        self.instance_cap = float(np.quantile(training_instances, 0.99))
        self.instance_scale = 0.25

        for i, agent in enumerate(world.agents):
            agent.name = 'agent %d' % i
            agent.id = i
            agent.silent = True
            agent.is_cloud = (i == AGENT_COUNT - 1)
            agent.machinenum = (
                DEFAULT_CLOUD_MACHINE_LIMIT if agent.is_cloud
                else DEFAULT_EDGE_MACHINE_LIMIT)
            agent.provisioned_capacity = (
                DEFAULT_CLOUD_CAPACITY if agent.is_cloud
                else DEFAULT_EDGE_CAPACITY)
            agent.previous_capacity = agent.provisioned_capacity
            agent.provisioning_updated = False
            agent.executed_provisioning_action = 0
            agent.slots_since_provisioning = 0

        self.reset_world(world)
        return world

    def reset_world(self, world):
        world.jobindex = 0
        world.instnum = 0

        # Reset only episode-boundary causal state. The workflow cursor remains
        # continuous, and the first step after reset consumes one new batch.
        world.fallback_slot_index = int(getattr(
            world, 'workflow_batch_index', 0))

        # Episode-level counter retained for deterministic trace/tie-break context.
        world.step_count = getattr(world, 'step_count', 0) + 1

        for agent in world.agents:
            agent.requested_load_ratio = 0.0
            agent.requested_rho_ema = 0.0
            agent.requested_rho_ema_initialized = False
            agent.state.c = np.zeros(world.dim_c)

        self._load_next_workflow_batch(
            world, reset_execution_state=True)

    def advance_workflow_batch(self, world):
        """Load the workflows offered in the next decision slot.

        The training driver calls this only after the preceding slot's
        execution metrics, reward, and info have been finalized. Offered
        workflows change, while the most recent measured latency/load and
        causal contention state remain available to the next observation.
        """
        self._load_next_workflow_batch(
            world, reset_execution_state=False)

    def _load_next_workflow_batch(
            self, world, reset_execution_state=False):
        world.jobs = []

        phase = getattr(world, 'workflow_phase', 'train')
        if phase == 'eval':
            range_start = int(getattr(world, 'workflow_eval_start', 8000))
            range_end = int(getattr(world, 'workflow_eval_end', 10000))
        else:
            range_start = int(getattr(world, 'workflow_train_start', 0))
            range_end = int(getattr(world, 'workflow_train_end', 8000))

        range_end = min(range_end, len(self.df_cache))
        # Freeze the actor collection once.  The paper protocol is defined for
        # exactly six actors and five workflows per actor; deriving the batch
        # width from a later/different view of world.agents can make the start
        # range inconsistent with the agents that are actually populated.
        agents = list(world.agents)
        if len(agents) != AGENT_COUNT:
            raise RuntimeError(
                'Workflow batching requires exactly %d agents; got %d.'
                % (AGENT_COUNT, len(agents)))
        records_per_slot = AGENT_COUNT * WORKFLOWS_PER_AGENT
        available = range_end - range_start
        if available < records_per_slot:
            raise ValueError(
                'Workflow split contains %d records but one decision slot '
                'requires %d.' % (available, records_per_slot))

        batch_index = int(getattr(
            world, 'workflow_batch_index',
            getattr(world, 'workflow_episode_index', 0)))
        offset_span = max(available - records_per_slot + 1, 1)
        batch_stride = records_per_slot + 1
        basic_index = (
            range_start
            + (batch_index * batch_stride) % offset_span)
        world.current_workflow_batch_index = batch_index
        world.workflow_batch_index = batch_index + 1
        world.workflow_episode_index = world.workflow_batch_index
        world.fallback_slot_index = batch_index
        record_indices = []
        run_seed = int(getattr(world, 'random_seed', 0))

        for agent_index, agent in enumerate(agents):
            agent.jobs = []
            agent.a_jobs = []
            agent.a_lambda = 0.0

            for j in range(WORKFLOWS_PER_AGENT):
                # Each of the six agents owns a disjoint five-row slice of
                # the decision slot's 30-row workflow batch.  Omitting the
                # agent offset silently repeated the same five CSV records
                # for every agent.
                row_index = (
                    basic_index
                    + agent_index * WORKFLOWS_PER_AGENT
                    + j)
                if not range_start <= row_index < range_end:
                    raise RuntimeError(
                        'Workflow row alignment escaped the active split: '
                        'agent_position=%d row=%d split=[%d,%d).' % (
                            agent_index, row_index,
                            range_start, range_end))
                record_indices.append(int(row_index))
                row = self.df_cache.iloc[row_index]
                job = Job()
                job.name = 'agent %d task %d' % (agent.id, j)
                job.raw_instnum = float(row['instnum'])
                job.instnum = float(max(
                    1.0, np.rint(min(job.raw_instnum, self.instance_cap) * self.instance_scale)))
                # The driver applies the current period's common realized-
                # demand multiplier to this trace-derived relative size.
                job.base_instnum = float(job.instnum)
                job.trace_record_index = int(row_index)
                job.trace_startindex = int(row['startindex'])
                job.trace_endindex = int(row['endindex'])
                job.deadline = _seeded_deadline_ms(run_seed, row_index)
                job.agentid = agent.id
                job.o_agentid = agent.id
                agent.jobs.append(job)
                world.jobs.append(job)

            agent.cpu = 96.0 * agent.machinenum
            agent.memory = 100.0 * agent.machinenum
            agent.spectrum = 10.0 * agent.machinenum
            agent.forecast_load = float(getattr(agent, 'forecast_load', 0.0))
            agent.mc_suggested_u = float(getattr(agent, 'mc_suggested_u', 0.0))
            agent.forecast_capacity = float(getattr(agent, 'forecast_capacity', DEFAULT_EDGE_CAPACITY))
            if reset_execution_state:
                self.update_agent_performance(agent, world)

        world.current_workflow_record_indices = record_indices
        if len(record_indices) != records_per_slot:
            raise RuntimeError(
                'Workflow batch construction produced %d records; expected %d.'
                % (len(record_indices), records_per_slot))
        if len(set(record_indices)) != records_per_slot:
            raise RuntimeError(
                'Workflow batch contains duplicate CSV rows: %r.'
                % record_indices)

    @staticmethod
    def _rebuild_executed_loads(world):
        for item in world.agents:
            item.a_lambda = 0.0
            item.a_jobs = []
        for job in world.jobs:
            destination = int(np.clip(
                int(getattr(job, 'agentid', AGENT_COUNT - 1)),
                0, len(world.agents) - 1))
            target = world.agents[destination]
            target.a_jobs.append(job)
            target.a_lambda += float(job.instnum)

    def apply_provisioning_actions(self, world):
        for agent in world.agents:
            agent.executed_provisioning_action = 0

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

    def _update_agent_performance_core(self, agent, world):
        agent.u = self._active_capacity(agent, world)
        arrival = max(float(getattr(agent, 'a_lambda', 0.0)), 0.0)
        rho = arrival / max(agent.u, 1.0)

        if rho < 0.95:
            queue_compute_delay = 0.0012 + 0.0040 * rho / max(1.0 - rho, 1e-6)
        else:
            queue_compute_delay = 0.0400 + 0.0200 * (rho - 0.95)

        communication_delay = 0.0080 if agent.is_cloud else 0.0008

        agent.communication_delay = float(communication_delay)
        agent.queue_compute_delay = float(queue_compute_delay)
        agent.latency = agent.communication_delay + agent.queue_compute_delay
        agent.load_ratio = rho
        agent.lu = rho
        agent.lu_s = rho

        # Deadline metrics are evaluated over the workflows actually executed
        # on this destination in the current decision slot.
        evaluated_jobs = list(getattr(agent, 'a_jobs', []))

        tardiness_values_ms = []
        misses = 0

        for job in evaluated_jobs:
            # Simulator latency is stored in seconds, while deadlines use ms.
            job.completion_time = float(agent.latency) * 1000.0

            tardiness_ms = max(
                0.0,
                float(job.completion_time) - float(job.deadline),
            )

            tardiness_values_ms.append(tardiness_ms)
            misses += int(tardiness_ms > 0.0)

        agent.deadline_misses = int(misses)
        agent.deadline_total = int(len(evaluated_jobs))

        # Raw reporting metrics in milliseconds.
        agent.tardiness_sum_ms = float(
            np.sum(tardiness_values_ms)
            if tardiness_values_ms else 0.0
        )

        agent.tardiness_mean_ms = float(
            np.mean(tardiness_values_ms)
            if tardiness_values_ms else 0.0
        )

        agent.tardiness_max_ms = float(
            np.max(tardiness_values_ms)
            if tardiness_values_ms else 0.0
        )

        # Reward-scale quantity retained separately from the raw metric.
        agent.executed_tardiness_penalty = float(
            0.5 * agent.tardiness_mean_ms / 1000.0
        )

    def update_world_performance(self, world, rebuild_loads=False):
        if rebuild_loads:
            self._rebuild_executed_loads(world)
        for item in world.agents:
            self._update_agent_performance_core(item, world)

    def update_agent_performance(self, agent, world):
        self._update_agent_performance_core(agent, world)

    def reward(self, agent, world):
        # c1 只是 action-independent 常数基线：保留它用于历史 reward
        # 尺度一致性。删除常数只会平移 critic target，不会“锐化梯度”
        # 或增加 reward 方差。
        c1 = 3500.0 / (len(world.agents) * 25.0)
        c2 = 1.0

        # 当前真正瓶颈是 Agent 学会“主动上 cloud 规避 edge risk”。
        # 因此降低 global D1 的相对支配、强化自身 workflow latency，
        # 同时把 risk 作为温和 credit，而不是主要优化目标。
        omega = 0.4          # global D1 weight
        risk_weight = 5.0   # attributable pre-fallback edge-risk weight
        load_weight = 200.0

        # --- R_global: 共同承担 D1 瓶颈 ---
        active_agents = [item for item in world.agents if int(getattr(item, 'deadline_total', 0)) > 0]
        max_latency = max((item.latency for item in active_agents), default=0.0)
        total_capacity = max(sum(item.u for item in world.agents), 1.0)
        d1 = max_latency / total_capacity
        d1_term = d1 * 1e6

        overload = max((max(float(item.load_ratio) - 1.0, 0.0) for item in world.agents), default=0.0)
        load_penalty = load_weight * overload

        edge_agents = [item for item in world.agents if not item.is_cloud]
        switch_ratio = float(np.mean([1.0 if getattr(item, 'provisioning_updated', False) else 0.0 for item in
                                      edge_agents])) if edge_agents else 0.0
        mean_capacity_change = float(np.mean([
            abs(float(getattr(item, 'u', 0.0)) - float(getattr(item, 'previous_capacity', 0.0))) / max(
                float(world.edge_capacity_ceiling), 1.0)
            for item in edge_agents
        ])) if edge_agents else 0.0
        provisioning_cost = (
                float(getattr(world, 'provisioning_switch_weight', 0.0)) * switch_ratio +
                float(getattr(world, 'provisioning_change_weight', 0.0)) * mean_capacity_change)

        # --- R_local: 个体责任精准追溯 ---
        local_latencies = [job.completion_time for job in agent.jobs]
        local_latency_term = float(np.mean(local_latencies)) if local_latencies else 0.0

        local_tardiness_penalties = [0.5 * max(0.0, job.completion_time - job.deadline) / 1000.0 for job in agent.jobs]
        local_tardiness_penalty = float(np.mean(local_tardiness_penalties)) if local_tardiness_penalties else 0.0

        # R_risk: 只按 Actor 的原始 edge 请求计算。
        # 不能使用 fallback 后的 job.agentid，否则被转到 cloud 后 risk 会被清零。
        # 主动选择 cloud 本身没有 edge-overload risk，它已经通过更高的真实
        # cloud latency 付出代价。
        requested_excess = []
        cloud_id = len(world.agents) - 1
        for job in agent.jobs:
            requested_id = int(getattr(
                job, 'requested_agentid',
                getattr(job, 'agentid', cloud_id)))
            if requested_id == cloud_id:
                requested_excess.append(0.0)
            else:
                requested_rho = float(getattr(
                    job, 'requested_target_rho',
                    getattr(
                        world.agents[requested_id],
                        'requested_load_ratio', 0.0)))
                requested_excess.append(
                    max(0.0, requested_rho - 1.0))

        local_requested_risk = (
            float(np.mean(requested_excess))
            if requested_excess else 0.0
        )
        risk_penalty = risk_weight * local_requested_risk

        # --- 结构化混合奖励计算 ---
        # 重点：提高 local latency 权重，防止“为了避 risk 主动上 cloud”；
        # risk 仍提供精准归因，但不再主导策略。
        reward_value = (
                c1
                - c2 * (
                    omega * d1_term
                    + (1.0 - omega) * local_latency_term
                )
                - load_penalty
                - local_tardiness_penalty
                - risk_penalty
                - provisioning_cost
        )

        # 记录内部字典，供 train.py 计算 RewardSpread 和 ORIGIN Fallback
        if not hasattr(world, 'last_reward_components_by_agent'):
            world.last_reward_components_by_agent = {}

        # 只统计真实 reactive fallback；主动选择 cloud 不算 fallback。
        fallback_count = sum(
            1 for job in agent.jobs
            if bool(getattr(job, 'was_fallback', False))
        )

        world.last_reward_components_by_agent[agent.id] = {
            'base': float(c1),
            'omega': float(omega),
            'd1_term': float(d1_term),
            'latency_term': float(local_latency_term),
            'local_latency_ms': float(local_latency_term),
            'local_tardiness_penalty': float(local_tardiness_penalty),
            'local_requested_risk': float(local_requested_risk),
            'local_requested_overload_excess': float(local_requested_risk),
            'risk_weight': float(risk_weight),
            'risk_penalty': float(risk_penalty),
            'load_penalty': float(load_penalty),
            'provisioning_cost': float(provisioning_cost),
            'fallback_count': int(fallback_count),
            'reward': float(reward_value),
        }

        if agent.id == 0:
            world.last_reward_components = {
                'base': float(c1),
                'omega': float(omega),
                'risk_weight': float(risk_weight),
                'max_active_latency_ms': float(max_latency * 1000.0),
                'mean_task_latency_ms': float(local_latency_term),
                'd1_term': float(d1_term),
                'latency_term': float(local_latency_term),
                'overload': float(overload),
                'load_penalty': float(load_penalty),
                'tardiness_penalty': float(local_tardiness_penalty),
                'risk_penalty': float(risk_penalty),
                'local_requested_risk': float(local_requested_risk),
                'provisioning_cost': float(provisioning_cost),
                'raw_team_reward': float(reward_value),
            }

        return float(reward_value)

    def observation(self, agent, world):
        """Normalized strict-concurrent observation for five action heads.

        The actor chooses five workflow destinations, therefore the five offered
        workflow loads are exposed separately and aligned one-to-one with the
        five categorical heads.

        Collision awareness is causal: requested_rho_ema contains only
        previously completed joint-request pressure.  It never contains the
        other actors' current-slot actions, so execution remains simultaneous.
        """
        fixed_capacity = float(getattr(
            world, 'fixed_edge_capacity', DEFAULT_EDGE_CAPACITY))
        edge_ceiling = float(getattr(
            world, 'edge_capacity_ceiling',
            DEFAULT_EDGE_CAPACITY_CEILING))
        cloud_capacity = float(getattr(
            world, 'cloud_capacity', DEFAULT_CLOUD_CAPACITY))

        def norm_rho(value):
            return float(np.clip(float(value), 0.0, 2.5))

        def norm_latency(value):
            # 20 ms reference keeps normal edge/cloud latency numerically visible
            # while preserving high-delay tails.
            return float(np.clip(float(value) / 0.020, 0.0, 5.0))

        def norm_capacity(node):
            ceiling = cloud_capacity if node.is_cloud else edge_ceiling
            return float(np.clip(
                float(getattr(node, 'u', 0.0)) / max(ceiling, 1.0),
                0.0, 1.5))

        requested_rho = float(getattr(
            agent, 'requested_load_ratio',
            getattr(agent, 'load_ratio', 0.0)))
        contention_ema = float(getattr(
            agent, 'requested_rho_ema', requested_rho))

        self_feat = [
            norm_rho(getattr(agent, 'load_ratio', 0.0)),
            norm_latency(getattr(agent, 'latency', 0.0)),
            norm_rho(requested_rho),
            norm_rho(contention_ema),
            1.0 if agent.is_cloud else 0.0,
            norm_capacity(agent),
        ]

        forecast_feature = 0.0
        provisioning_delta_feature = 0.0
        if not getattr(world, 'no_forecast', False):
            forecast_min = float(getattr(
                world, 'forecast_feature_min', 0.0))
            forecast_max = float(getattr(
                world, 'forecast_feature_max', 1.0))
            forecast_feature = float(np.clip(
                (
                    float(getattr(agent, 'forecast_load', 0.0))
                    - forecast_min
                )
                / max(
                    forecast_max - forecast_min,
                    1e-12),
                0.0, 1.0))

        if not agent.is_cloud and not getattr(world, 'no_mc', False):
            provisioning_delta_feature = float(np.clip(
                (float(getattr(agent, 'u', fixed_capacity)) - fixed_capacity)
                / max(edge_ceiling - fixed_capacity, 1.0),
                -1.0, 1.0))

        extra_feat = [
            forecast_feature,
            provisioning_delta_feature,
        ]

        jobs = list(agent.jobs[:WORKFLOWS_PER_AGENT])
        offered_total = sum(float(job.instnum) for job in jobs)

        job_summary = [
            float(np.clip(
                offered_total / max(fixed_capacity, 1.0),
                0.0, 5.0)),
            float(len(jobs)) / float(WORKFLOWS_PER_AGENT),
        ]

        # Critical: five workflow sizes align exactly with five action heads.
        workflow_feat = []
        for index in range(WORKFLOWS_PER_AGENT):
            if index < len(jobs):
                workflow_feat.append(float(np.clip(
                    float(jobs[index].instnum)
                    / max(fixed_capacity, 1.0),
                    0.0, 3.0)))
            else:
                workflow_feat.append(0.0)

        # Every possible alternative destination exposes:
        # executed rho, latency, last requested rho, causal contention EMA,
        # and installed capacity.
        comm = []
        for other in world.agents:
            if other is agent:
                continue

            other_requested_rho = float(getattr(
                other, 'requested_load_ratio',
                getattr(other, 'load_ratio', 0.0)))
            other_contention_ema = float(getattr(
                other, 'requested_rho_ema',
                other_requested_rho))

            comm.extend([
                norm_rho(getattr(other, 'load_ratio', 0.0)),
                norm_latency(getattr(other, 'latency', 0.0)),
                norm_rho(other_requested_rho),
                norm_rho(other_contention_ema),
                norm_capacity(other),
            ])

        return np.asarray(
            self_feat
            + extra_feat
            + job_summary
            + workflow_feat
            + comm,
            dtype=np.float32)

    def info(self, agent, world):
        return {
            'latency': float(getattr(agent, 'latency', 0.0)),
            'communication_delay': float(getattr(agent, 'communication_delay', 0.0)),
            'queue_compute_delay': float(getattr(agent, 'queue_compute_delay', 0.0)),
            'load': float(getattr(agent, 'load_ratio', 0.0)),
            'requested_load_ratio': float(getattr(agent, 'requested_load_ratio', getattr(agent, 'load_ratio', 0.0))),
            'a_lambda': float(getattr(agent, 'a_lambda', 0.0)),
            'raw_u': float(getattr(agent, 'u', 0.0)),
            'capacity_ceiling': float(
                getattr(world, 'cloud_capacity', DEFAULT_CLOUD_CAPACITY) if agent.is_cloud else
                getattr(world, 'edge_capacity_ceiling', DEFAULT_EDGE_CAPACITY_CEILING)),
            # Raw deadline metrics for held-out evaluation.
            # The backward-compatible key "tardiness" now means the mean raw
            # tardiness of workflows executed at this node, in milliseconds.
            'tardiness': float(
                getattr(agent, 'tardiness_mean_ms', 0.0)
            ),
            'tardiness_mean_ms': float(
                getattr(agent, 'tardiness_mean_ms', 0.0)
            ),
            'tardiness_sum_ms': float(
                getattr(agent, 'tardiness_sum_ms', 0.0)
            ),
            'tardiness_max_ms': float(
                getattr(agent, 'tardiness_max_ms', 0.0)
            ),
            'tardiness_penalty': float(
                getattr(agent, 'executed_tardiness_penalty', 0.0)
            ),
            'deadline_misses': int(
                getattr(agent, 'deadline_misses', 0)
            ),
            'deadline_total': int(
                getattr(agent, 'deadline_total', 0)
            ),
            'active_task_count': int(getattr(agent, 'deadline_total', 0)),
            'provisioning_updated': int(bool(getattr(agent, 'provisioning_updated', False))),
            'provisioning_action': int(getattr(agent, 'executed_provisioning_action', 0)),
            'capacity_change': float(
                abs(float(getattr(agent, 'u', 0.0)) - float(getattr(agent, 'previous_capacity', 0.0)))),
            'slots_since_provisioning': int(getattr(agent, 'slots_since_provisioning', 0)),
        }
