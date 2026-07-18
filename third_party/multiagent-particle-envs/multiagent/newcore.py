# physical/external base state of all entites
import random
from multiagent.utils import update_state, gather_action
import numpy as np
agentnum = 5
class EntityState(object):
    def __init__(self):
        #this is inherited by agent and job(Entity.EntityState)\
        self.lu_s = 1
        self.need = False
        self.willing = False

        # self.cpu = 96
        # self.memory = 100
        # self.spectrum = 10
        # self.instnum = 0
        #这个agent产生的task实际运行在哪个agent id上

# state of agents (including communication and internal/mental state)
class AgentState(EntityState):
    def __init__(self):
        super(AgentState, self).__init__()
        self.instnum = 0
        self.task = []
        # communication utterance
        self.c = None


# action of the agent
class Action(object):
    def __init__(self):
        print("agent.action create an action")
        # physical action
        self.a = None
        self.u = None  # <--- 确保这里有 u 服务能力
        # communication action
        self.c = None


# properties and state of physical world entity
class Entity(object):
    def __init__(self):
        # name
        self.name = ''
        # properties:
        self.cpu = 96
        self.memory = 100
        self.spectrum = 10
        # # color
        # # max speed and accel
        # self.max_speed = None
        # self.accel = None
        # state
        self.state = EntityState()
        # mass
        self.initial_mass = 1.0

    @property
    def mass(self):
        return self.initial_mass

# properties of task entities
class Job(Entity):
    def __init__(self):
        self.name= ''
        self.index = 0
        self.jobname = ''
        self.startindex = 0
        self.endindex = 0
        self.agentid = 0
        self.o_agentid = 0
        self.instnum = 10
        self.done = False
        self.preworker = 0
        self.worker = 0
        self.transfer = False
        # === 【新增】：软截止期物理属性 ===
        self.deadline = 2.0  # 基础软截止期 (ms)
        self.completion_time = 0.0
        super(Job, self).__init__()



class Agent(Entity):
    def __init__(self):
        super(Agent, self).__init__()  # call parent class Entity's init()
        self.id = 0
        # agents are willing to lend resources
        self.willing = False
        self.need = False
        self.machinenum = 20
        self.instnum = 0
        # cannot send communication signals
        self.silent = True
        # # physical motor noise amount
        self._lambda = 5
        #the actual lambda
        self.a_lambda = 0
        self.lu = 0
        self.u = 0
        self.lu_s = 0
        self.weight = 0
        # cannot observe the world
        self.blind = False
        self.W_s = 0
        self.jobs = []
        #the actual jobs
        self.a_jobs = []
        # communication noise amount
        self.c_noise = None
        # control range
        self.u_range = 1
        # state
        self.state = AgentState()
        # action
        self.action = Action()
        # script behavior to execute
        self.action_callback = None


# multi-agent world
class World(object):
    def __init__(self):
        # list of agents and entities (can change at execution-time!)
        self.agents = []
        self.agentnumber = 0
        self.jobs = []
        self.instnum = 0
        # record the last job in the world (for one batch)
        self.jobindex = 0
        # action dimensionality
        self.jobnumber = 0
        # communication channel dimensionality
        self.dim_c = 0
        # simulation timestep
        self.dt = 0.1
        # contact response parameters
        self.contact_force = 1e+2
        self.contact_margin = 1e-3

    # return all entities in the world
    @property
    def entities(self):
        return self.agents
        # return self.agents + self.jobs

    # return all agents controllable by external policies
    @property
    def policy_agents(self):
        return [agent for agent in self.agents if agent.action_callback is None]

    # return all agents controlled by world scripts
    @property
    def scripted_agents(self):
        return [agent for agent in self.agents if agent.action_callback is not None]

    # update state of the world
    def step(self):
        # set actions for scripted agents  不会进来 空的
        for agent in self.scripted_agents:
            agent.action = agent.action_callback(agent, self)

        p_force = [None] * len(self.entities)
        # p_force = self.apply_action_force(p_force)

        gather_action(self)
        update_state(self)
        #需要更新所有实体entity的状态
        self.integrate_state(p_force)
        # update agent state 更新的是通信状态
        for agent in self.agents:
            self.update_agent_state(agent)

    # gather agent action forces
    def apply_action_force(self, p_force):
        # set applied forces
        # update_action(self)
        for i,agent in enumerate(self.agents):
            noise = np.random.randn(*agent.action.u.shape) * agent.u_noise if agent.u_noise else 0.0
            p_force[i] = agent.action.u + noise
        return p_force

    # gather physical forces acting on entities
    def apply_environment_force(self, p_force):
        # simple (but inefficient) collision response
        for a,entity_a in enumerate(self.entities):
            for b,entity_b in enumerate(self.entities):
                if(b <= a): continue
                [f_a, f_b] = self.get_collision_force(entity_a, entity_b)
                if(f_a is not None):
                    if(p_force[a] is None): p_force[a] = 0.0
                    p_force[a] = f_a + p_force[a]
                if(f_b is not None):
                    if(p_force[b] is None): p_force[b] = 0.0
                    p_force[b] = f_b + p_force[b]
        return p_force

    # integrate physical state
    def integrate_state(self, p_force):
        for i, entity in enumerate(self.entities):
            if isinstance(entity, Agent):
                # 检查动作是否存在且不为空
                if entity.action.u is not None:
                    # MADDPG 默认输出通常是 list 或 ndarray，取第一维作为 u 的控制信号
                    raw_u_signal = entity.action.u[0] if isinstance(entity.action.u,
                                                                    (list, np.ndarray)) else entity.action.u

                    # --- 维度映射逻辑 ---
                    # 假设网络输出 -1 到 1，我们需要将其映射到 [0.1, machinenum]
                    # 映射公式：u = (signal + 1) / 2 * (max - min) + min
                    min_u = 0.1
                    max_u = float(entity.machinenum)
                    mapped_u = ((raw_u_signal + 1.0) / 2.0) * (max_u - min_u) + min_u

                    # 赋值给 Agent 物理属性
                    entity.u = np.clip(mapped_u, min_u, max_u)

            # --- 同步状态到 EntityState (供 Observation 观察) ---
            # 只有同步到 state 对象中，后续的 observation 才能感知到物理变化
            entity.state.instnum = getattr(entity, 'instnum', 0)
            entity.state.lu_s = getattr(entity, 'lu_s', 0)

            # 重要：把计算出的 u 也存入 state，方便 Agent 观察自己的服务能力
            if hasattr(entity, 'u'):
                entity.state.u_val = entity.u
    def update_agent_state(self, agent):
        # set communication state (directly for now)
        if agent.silent:
            agent.state.c = np.zeros(self.dim_c)
        else:
            noise = np.random.randn(*agent.action.c.shape) * agent.c_noise if agent.c_noise else 0.0
            agent.state.c = agent.action.c + noise

    # get collision forces for any contact between two entities
    def get_collision_force(self, entity_a, entity_b):
        if (not entity_a.collide) or (not entity_b.collide):
            return [None, None] # not a collider
        if (entity_a is entity_b):
            return [None, None] # don't collide against itself
        # compute actual distance between entities
        delta_pos = entity_a.state.p_pos - entity_b.state.p_pos
        dist = np.sqrt(np.sum(np.square(delta_pos)))
        # minimum allowable distance
        dist_min = entity_a.size + entity_b.size
        # softmax penetration
        k = self.contact_margin
        penetration = np.logaddexp(0, -(dist - dist_min)/k)*k
        force = self.contact_force * delta_pos / dist * penetration
        force_a = +force if entity_a.movable else None
        force_b = -force if entity_b.movable else None
        return [force_a, force_b]