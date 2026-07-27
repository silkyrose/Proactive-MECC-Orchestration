import math
import hashlib


def gather_action(self):
    n_agents = len(self.agents)
    cloud_id = n_agents - 1
    world = getattr(self, 'world', self)

    # --- 第一阶段：初始化与重置 ---
    for agent in self.agents:
        agent.a_jobs = []  # 清空实际执行队列
        agent.a_lambda = 0  # 清空负载计数器

        # 统计任务产生量，记录原始发起者 (o_agentid) 供诊断追踪
        for job in agent.jobs:
            job.o_agentid = agent.id

        if not hasattr(agent, 'u') or agent.u < 0.1:
            agent.u = 0.1

    # --- 第二阶段：分发任务 (根据 Action) ---
    for agent in self.agents:
        for job in agent.jobs:
            target_id = int(job.agentid)

            if target_id < 0 or target_id >= n_agents:
                target_id = cloud_id

            # 保留 Actor 的原始请求。后续即使发生 fallback，也不能用
            # fallback 后的 job.agentid 把原始 edge-risk “洗掉”。
            job.requested_agentid = int(target_id)
            job.requested_target_rho = 0.0
            job.was_fallback = False

            # 分发任务
            self.agents[target_id].a_jobs.append(job)
            self.agents[target_id].a_lambda += job.instnum

    # --- 第三阶段：计算负载与无偏云卸载 (Seeded Unbiased Tie-break) ---
    # A real within-episode slot token is required.  The old fallback used
    # step_count, which changed only on reset_world(), so all 25 slots of an
    # episode could share the same victim ordering.
    run_seed = int(getattr(world, 'random_seed', 0))
    episode = int(getattr(world, 'workflow_episode_index', 0))
    slot = int(getattr(world, 'fallback_slot_index', 0))
    world.fallback_slot_index = slot + 1

    def fallback_priority_key(job, edge_id):
        # 物理防替罪羊：基于五个维度的强哈希，保证同等条件下准入顺序的公平性与可复现性
        trace_id = getattr(job, 'trace_record_index', 0)
        seed_str = f"{run_seed}_{episode}_{slot}_{edge_id}_{trace_id}"
        return hashlib.md5(seed_str.encode('utf-8')).hexdigest()

    for agent in self.agents:
        if agent.u <= 0:
            agent.u = 0.1  # 防止除零

        agent.lu = agent.a_lambda / agent.u
        agent.lu_s = agent.lu
        agent.requested_load_ratio = float(agent.lu_s)

        # Causal contention memory. This is computed only after all actors have
        # already produced the current simultaneous joint action. It is exposed
        # only in the NEXT observation.
        alpha = float(getattr(world, 'contention_ema_alpha', 0.5))
        alpha = min(max(alpha, 0.0), 1.0)
        previous_ema = float(getattr(
            agent, 'requested_rho_ema', agent.requested_load_ratio))
        initialized = bool(getattr(
            agent, 'requested_rho_ema_initialized', False))

        if initialized:
            agent.requested_rho_ema = float(
                alpha * agent.requested_load_ratio
                + (1.0 - alpha) * previous_ema)
        else:
            agent.requested_rho_ema = float(agent.requested_load_ratio)
            agent.requested_rho_ema_initialized = True

        # 所有请求该目标的 workflow 都记录同一个 pre-fallback rho。
        # 这样谁参与了一个过载 edge 请求，谁就保留自己的 risk credit。
        for job in agent.a_jobs:
            job.requested_target_rho = float(agent.requested_load_ratio)

        agent.state.lu_s = agent.lu_s
        agent.state.need = False
        agent.state.willing = True

        # 如果当前边缘节点过载，且开启了云回退，进行哈希排序
        if agent.state.lu_s >= 1.0 and len(agent.a_jobs) > 0 and getattr(self, 'cloud_fallback', True) and agent.id != cloud_id:
            # 排序后，pop() 会确定性地、伪随机地弹出一个任务，彻底打破 FCFS 和高 ID 偏置
            agent.a_jobs.sort(key=lambda j: fallback_priority_key(j, agent.id))

        loop_count = 0
        max_loops = len(agent.a_jobs) + 1

        while agent.state.lu_s >= 1.0 and len(agent.a_jobs) > 0:
            loop_count += 1
            if loop_count > max_loops:
                break

            if not getattr(self, 'cloud_fallback', True):
                agent.state.need = True
                agent.state.willing = False
                break
            if agent.id == cloud_id:
                break

            agent.state.need = True
            agent.state.willing = False

            # 基于上方的哈希排序，此处弹出的受害者是无偏的
            job = agent.a_jobs.pop()
            agent.a_lambda -= job.instnum

            # 扔给云。只改变真实执行目的地，不改变 requested_agentid
            # 和 requested_target_rho。
            self.agents[cloud_id].a_jobs.append(job)
            self.agents[cloud_id].a_lambda += job.instnum
            job.agentid = cloud_id
            job.was_fallback = True

            # 重新计算
            agent.lu = agent.a_lambda / agent.u
            agent.state.lu_s = agent.lu

        if agent.state.lu_s >= 1.0:
            agent.state.need = True


def update_state(self):
    for i, agent in enumerate(self.agents):
        instnum = 0
        result = []
        entity = []
        for job in agent.a_jobs:
            instnum += job.instnum
            job.agentid = agent.id
            agent.state.instnum = instnum
        for job in agent.jobs:
            entity.append(job.instnum)
            entity.append(job.agentid)
            result.append(job.agentid)
        agent.state.task = entity