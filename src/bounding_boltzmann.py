import matplotlib.pyplot as plt

import numpy as np
from itertools import product


action_dim = 10
num_agents = 5
tau = 1

def boltzmann_probas(q):
    val = np.exp(q/tau)
    return val / val.sum(1)[:, None]

def run_xp(action_dim, num_agents):
    q_values = np.random.random(size=(num_agents,action_dim))
    new_q_values = np.random.random(size=(num_agents,action_dim))
    norm_diff = np.max(np.abs(q_values - new_q_values))

    global_actions = np.array(list(
        product(*[np.arange(action_dim) for _ in range(num_agents)])
    ))

    # compute global probas
    q_probas = boltzmann_probas(q_values)
    global_probas = np.stack([
        q_probas[i, global_actions[:,i]]
        for i in range(num_agents)
    ])
    global_probas = np.prod(global_probas, 0)

    # compute new global probas
    new_q_probas = boltzmann_probas(new_q_values)
    new_global_probas = np.stack([
        new_q_probas[i, global_actions[:,i]]
        for i in range(num_agents)
    ])
    new_global_probas = np.prod(new_global_probas, 0)

    # compute sum of differences
    variation = np.sum(np.abs(global_probas - new_global_probas))

    return variation, norm_diff

range_num_agents = np.arange(3,5)
range_num_actions = np.arange(2, 10)
num_runs = 30

results = np.zeros((range_num_agents.size, range_num_actions.size, num_runs))
for i, num_agents in enumerate(range_num_agents):
    for j, action_dim in enumerate(range_num_actions):
        print(num_agents, action_dim)
        for k in range(num_runs):
            variation, norm_diff = run_xp(action_dim, num_agents)
            beta = (variation/num_agents)/norm_diff
            results[i, j, k] = beta

fig, ax = plt.subplots()
results = results.mean(-1)
for i, action_dim in enumerate(range_num_actions):
    ax.plot(range_num_agents, results[:, i], label=f"|A| = {action_dim}")
plt.legend()
plt.show()
