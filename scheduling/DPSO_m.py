import numpy as np

def objective_function(x):
    # 双目标优化的目标函数
    # 这里使用示例函数，可以根据实际问题进行修改
    f1 = x[0]**2
    f2 = (x[0]-2)**2
    return f1, f2

def evaluate_population(population):
    # 计算种群中每个个体的适应度值
    fitness = np.zeros((population.shape[0], 2))
    for i in range(population.shape[0]):
        fitness[i] = objective_function(population[i])
    return fitness

def initialize_population(population_size, num_variables):
    # 初始化种群
    population = np.random.randint(0, 10, size=(population_size, num_variables))
    return population

def update_velocity(velocity, position, pbest_position, gbest_position, w, c1, c2):
    # 更新粒子的速度
    r1 = np.random.rand(*position.shape)
    r2 = np.random.rand(*position.shape)
    new_velocity = w * velocity + c1 * r1 * (pbest_position - position) + c2 * r2 * (gbest_position - position)
    return new_velocity

def update_position(position, velocity):
    # 更新粒子的位置
    new_position = position + velocity
    return new_position

def nondominated_sort(fitness):
    # 非支配排序
    num_individuals = fitness.shape[0]
    dominates = np.zeros((num_individuals, num_individuals))
    dominated_by = np.zeros(num_individuals)
    fronts = []
    front = []
    ranks = np.zeros(num_individuals)

    for i in range(num_individuals):
        for j in range(i + 1, num_individuals):
            if all(fitness[i] <= fitness[j]) and any(fitness[i] < fitness[j]):
                dominates[i, j] = 1
                dominated_by[j] += 1
            elif all(fitness[j] <= fitness[i]) and any(fitness[j] < fitness[i]):
                dominates[j, i] = 1
                dominated_by[i] += 1

    front = np.where(dominated_by == 0)[0]
    fronts.append(front)
    rank = 1

    while len(front) > 0:
        next_front = []
        for i in front:
            ranks[i] = rank
            for j in np.where(dominates[i] == 1)[0]:
                dominated_by[j] -= 1
                if dominated_by[j] == 0:
                    next_front.append(j)
        rank += 1
        front = next_front
        if len(front) > 0:
            fronts.append(front)

    return fronts, ranks

def crowding_distance(fitness, front):
    # 拥挤度计算
    num_individuals = len(front)
    distances = np.zeros(num_individuals)
    for i in range(2):
        sorted_indices = np.argsort(fitness[front, i])
        distances[sorted_indices[0]] = np.inf
        distances[sorted_indices[-1]] = np.inf
        for j in range(1, num_individuals - 1):
            distances[sorted_indices[j]] += fitness[front[sorted_indices[j+1]], i] - fitness[front[sorted_indices[j-1]], i]
    return distances

def select_by_crowding_tournament(fronts, ranks, fitness, population_size):
    # 使用拥挤度比较选择个体
    selected_population = np.zeros((population_size, fitness.shape[1]))
    num_individuals = 0
    front_index = 0

    while num_individuals < population_size:
        front = fronts[front_index]
        num_remaining = population_size - num_individuals
        if len(front) <= num_remaining:
            selected_population[num_individuals:num_individuals+len(front)] = fitness[front]
            num_individuals += len(front)
        else:
            distances = crowding_distance(fitness, front)
            sorted_indices = np.argsort(distances)[::-1]
            selected_population[num_individuals:] = fitness[front[sorted_indices[:num_remaining]]]
            num_individuals = population_size

        front_index += 1

    return selected_population

def dpso(population_size, num_generations, num_variables, w, c1, c2):
    population = initialize_population(population_size, num_variables)
    velocity = np.zeros_like(population)
    pbest_position = population.copy()
    gbest_position = None

    for generation in range(num_generations):
        fitness = evaluate_population(population)

        fronts, ranks = nondominated_sort(fitness)

        if gbest_position is None:
            gbest_position = fitness[fronts[0][0]]
        else:
            gbest_position = np.vstack((gbest_position, fitness[fronts[0][0]]))

        selected_population = select_by_crowding_tournament(fronts, ranks, fitness, population_size)

        velocity = update_velocity(velocity, population, pbest_position, gbest_position, w, c1, c2)
        population = update_position(population, velocity)

        pbest_fitness = evaluate_population(pbest_position)
        for i in range(population_size):
            if ranks[i] == 0:
                if all(fitness[i] <= pbest_fitness[i]) and any(fitness[i] < pbest_fitness[i]):
                    pbest_position[i] = population[i]

    return gbest_position


# 设置算法参数
population_size = 50  # 种群大小
num_generations = 100  # 迭代次数
num_variables = 1  # 变量维度
w = 0.5  # 惯性权重
c1 = 1.0  # 学习因子 c1
c2 = 1.0  # 学习因子 c2

# 运行DPSO算法
results = dpso(population_size, num_generations, num_variables, w, c1, c2)

# 输出最终结果
print("Final Results:")
for i, result in enumerate(results):
    print(f"Solution {i+1}:")
    print(f"Objective 1: {result[0]}")
    print(f"Objective 2: {result[1]}")
    print()
