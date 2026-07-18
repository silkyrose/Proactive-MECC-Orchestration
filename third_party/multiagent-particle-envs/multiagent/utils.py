import math
import re


def gather_action(self):



    n_agents = len(self.agents)
    cloud_id = n_agents - 1

    # --- 第一阶段：初始化与重置 ---
    for agent in self.agents:
        agent.a_jobs = []  # 清空实际执行队列
        agent.a_lambda = 0  # 清空负载计数器

        # 统计任务产生量
        for job in agent.jobs:
            job.o_agentid = agent.id

            # ========================================================
        # 【核心修复点 1】: 不要在这里重新计算 u！
        # agent.u 已经在 newcore.py 的 integrate_state 中被神经网络的动作赋值了
        # ========================================================

        # 原来的旧代码（必须注释掉或删除）：
        # agent.u = min(agent.cpu / 0.5, agent.memory / 0.3, ...)

        # 【核心修复点 2】: 增加保底机制 (Safety Net)
        # 因为刚开始训练时，神经网络可能输出 0，导致 u=0，系统直接崩盘
        # 我们强制 u 至少为 0.1 (或者你可以设为 agent.machinenum * 0.1)
        if not hasattr(agent, 'u') or agent.u < 0.1:
            agent.u = 0.1

        # 如果你想让训练初期稳一点，可以给个基础值（可选）
        # agent.u += 5.0

    # --- 第二阶段：分发任务 (根据 Action) ---
    for agent in self.agents:
        for job in agent.jobs:
            target_id = int(job.agentid)

            if target_id < 0 or target_id >= n_agents:
                target_id = cloud_id

            # 分发任务
            self.agents[target_id].a_jobs.append(job)
            self.agents[target_id].a_lambda += job.instnum

    # --- 第三阶段：计算负载与云卸载 ---
    for agent in self.agents:
        # # --- 核试验开始 ---
        # # 强制给足资源，绕过所有神经网络和映射逻辑
        # if agent.a_lambda > 0:
        #     agent.u = agent.a_lambda * 2.0
        # else:
        #     agent.u = 200.0
        #
        # print(f"GOD MODE CHECK: Lambda={agent.a_lambda}, Force U={agent.u}")
        # # --- 核试验结束 ---

        # if agent.id == 0:  # 只看第一个 Agent 刷屏少一点
            # print(f"DEBUG: Agent 0 -> Lambda(任务量): {agent.a_lambda}, U(资源量): {agent.u}, MaxMachine: {agent.machinenum}")
        # 这就像学骑自行车时的辅助轮，能防止一开始摔太惨 (-1500)
        if agent.u <= 0:
            agent.u = 0.1  # 仅仅防止除以0，不要去帮它适应 lambda

        # 计算利用率
        agent.lu = agent.a_lambda / agent.u
        agent.lu_s = agent.lu / max(1, agent.machinenum)

        # 更新状态
        agent.state.lu_s = agent.lu_s
        agent.state.need = False
        agent.state.willing = True

        # 过载处理 (卸载到云)
        # 增加一个保护：如果 u 太小导致 lu_s 极大，循环次数限制一下，防止卡死
        loop_count = 0
        max_loops = len(agent.a_jobs) + 1

        if agent.state.lu_s >= 1.0 and len(agent.a_jobs) > 0:
            loop_count += 1
            if loop_count > max_loops:  # 死循环保护
                break

            if agent.id == cloud_id:
                # Cloud 过载，记录日志但不崩溃
                # print(f"Cloud overloaded: lu_s={agent.state.lu_s}")
                break

            agent.state.need = True
            agent.state.willing = False

            # 移除任务
            job = agent.a_jobs.pop()
            agent.a_lambda -= job.instnum

            # 扔给云
            self.agents[cloud_id].a_jobs.append(job)
            self.agents[cloud_id].a_lambda += job.instnum
            job.agentid = cloud_id

            # 重新计算
            agent.lu = agent.a_lambda / agent.u
            agent.state.lu_s = agent.lu / max(1, agent.machinenum)

        # 资源状态更新
        # 这里你可以保留之前的逻辑，或者简化
        if agent.state.lu_s >= 1.0:
            agent.state.need = True


def calculate_delay(self):
    total_latency = 0

    for agent in self.agents:
        # 这里的 lambda 是处理后的实际到达率，u 是计算出的服务率
        lam = agent.a_lambda
        mu = agent.u

        # 避免分母为 0 或负载超过 1 的情况（虽然你在 gather_action 里处理了云卸载）
        if mu > lam + 0.01:  # 留一点点 buffer
            agent.delay = 1.0 / (mu - lam)
        else:
            # 【重要】如果 Agent 作死让 u < lambda，给它一个巨大的固定延迟（比如 10秒）
            # 这就是强化学习的“撞墙”反馈
            agent.delay = 10.0

        agent.total_node_delay = agent.delay * lam
        total_latency += agent.total_node_delay

    return total_latency

def update_state(self):
    # Count all jobs and recalculate the resource remand
    # print("entering function update_state")

    for i, agent in enumerate(self.agents):
        # print("state is:", agent.state.need, agent.state.willing, agent.state.lu_s)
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
            # print("111111111111111",job.agentid)
            result.append(job.agentid)
        agent.state.task = entity
        # 更新agent的状态
        # agent.state.instnum = instnum
        # print("Offloading scheme is:", result)