from itertools import product

import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool
import pandas as pd
from pathlib import Path

from src.sl_qlearning import run_qlearning
from src.multiscale_qlearning import run_mqlearning
# from src.dec_qlearning import run_qlearning as run_dec_qlearning
from src.utils import (
    get_interaction_graph,
    get_optimal_dag_levels,
    get_powers, 
)

# 16 turbines
layout_x = [0.8915,0.8915,0.8915,2.0886,2.0891,2.0882,3.2857,3.2853,3.2853,3.2853,3.2857,4.4824,4.4824,4.4824,4.4828,4.4819]
layout_y = [5.1693,3.7432,2.3172,5.1687,3.7435,2.3180,6.5941,5.1694,3.7434,2.3173,0.8922,6.5949,5.1688,3.7428,2.3176,0.8921]
Cx = [x*1e3 for x in layout_x]
Cy = [y*1e2 for y in layout_y]
# Cy = [y*1e2*2/3 for y in layout_y]
assert len(Cx) == len(Cy)

# Create agents
agents = [
    np.array([x,y, 0]) for (x,y) in zip(Cx, Cy)
]
num_agents = len(agents)
yaw_lb = 0
yaw_ub = 40
interaction_graph = get_interaction_graph(Cx, Cy)
velocity = 8

num_trials = 5   #00
num_iter = int(5e5)
discrete_step = 1
states = np.arange(yaw_lb, yaw_ub+1, discrete_step)
actions = np.array([-1,0,1]) * discrete_step
optimal_states = np.array([0,0,0]) 
interaction_type = "all"
all_levels = np.arange(len(Cx))
all_learning_rates_expo = np.linspace(1, 0.51, int(all_levels.max()+1))
network_levels = get_optimal_dag_levels(interaction_graph)
neighborhood_groups = np.eye(interaction_graph.shape[0]) + (interaction_graph.astype(bool) | interaction_graph.astype(bool).T).astype(int)

def get_power_fn(yaws, graph):
    total = sum(get_powers(
        yaws, velocity=velocity, interactions=interaction_type, interaction_graph=graph
    ))
    return np.ones_like(yaws)*total

def get_power_decompo(yaws, graph, groups):
    powers = get_powers(
        yaws, velocity=velocity, interactions=interaction_type, interaction_graph=graph
    )
    return np.sum(np.tile(powers, (yaws.shape[0],1))*groups,1)

alg_calls_fn = [
    #LQL
    lambda initial_state: run_qlearning(
            agents, local_states=states, actions=actions, s0=initial_state.copy(),
            num_episodes=1, num_iter=num_iter, return_history=True, partial_obs=True,
            discount=0.75, epsilon = 0.2, lr = 0.1,
            get_power_fn=lambda y: get_power_fn(y, interaction_graph), 
            get_output_fn=lambda y: get_power_fn(y, interaction_graph), 
            lr_exponents=1, explo="boltzmann", gain=2
    ),
    # #MQL totalR
    lambda initial_state: run_mqlearning(
            agents, local_states=states, actions=actions, s0=initial_state.copy(),
            num_episodes=1, num_iter=num_iter, return_history=True, partial_obs=True,
            discount=0.75, epsilon = 0.2, lr = 0.1,
            get_power_fn=lambda y: get_power_fn(y, interaction_graph), 
            get_output_fn=lambda y: get_power_fn(y, interaction_graph), 
            lr_exponents=all_learning_rates_expo[all_levels.astype(int)],
            explo="boltzmann", gain=2
    ),
    # # NetworkMQL (so local R)
    lambda initial_state: run_mqlearning(
            agents, local_states=states, actions=actions, s0=initial_state.copy(),
            num_episodes=1, num_iter=num_iter, return_history=True, partial_obs=True,
            discount=0.75, epsilon = 0.2, lr = 0.1,
            get_power_fn=lambda y: get_power_decompo(y, interaction_graph, neighborhood_groups), 
            get_output_fn=lambda y: get_power_fn(y, interaction_graph), 
            lr_exponents=all_learning_rates_expo[network_levels.astype(int)],
            explo="boltzmann", gain=2
    ),
]

alg_calls_name = [
   "IQL",
   "MQL",
   "NetMQL"
]

num_alg = len(alg_calls_fn)

def run_algo_xps(call, num_agents=num_agents):
    alg_call_id, irun = call
    print("Run", (alg_call_id, irun))
    np.random.seed(2010+5+irun)
    initial_state = np.zeros(num_agents)
    policies, qvalues, last_yaws, last_power, history = alg_calls_fn[alg_call_id](initial_state)
    output = np.array(history[0]["power"])
    reward = np.array(history[0]["reward"])
    qvalues_output = np.stack(list(qvalues.values()))
    return call, output, qvalues_output, last_yaws, last_power, history

if __name__ == "__main__":
    with Pool(num_alg) as pool:
        identifiers, output, qvalues_output, last_yaws, last_power, history = zip(
            *pool.map(run_algo_xps, product(range(num_alg), range(num_trials)))
        )
    results_output = np.array(output).reshape(num_alg, num_trials, num_iter+1)
    rewards_output = np.array([h[0]["reward"] for h in history]).reshape(
        num_alg, num_trials, num_iter, num_agents
    )
    # totalrewards_output = np.array([h[0]["totalreward"] for h in history]).reshape(
        # num_alg, num_trials, num_iter, num_agents
    # )
    qvalues_output = np.array(qvalues_output).reshape(
        num_alg, num_trials, num_agents, states.shape[0], actions.shape[0]
    )
    lr_output = np.array([h[0]["learning_rates"] for h in history]).reshape(
        num_alg, num_trials, num_iter, num_agents
    )
    state_output = np.array([h[0]["state"] for h in history]).reshape(
        num_alg, num_trials, num_iter+1, num_agents
    )
    #tobedig
    qvalues_evol = np.array([h[0]["qvals"] for h in history]).reshape(
        num_alg, num_trials, num_iter, len(actions)
    )
    # save results
    for alg_call_id in range(num_alg):
        ofolder = Path("data") / alg_calls_name[alg_call_id]
        ofolder.mkdir(exist_ok=True)
        np.save(
            ofolder / f"qvalues_output",
            qvalues_output[alg_call_id]
        )
        np.savetxt(
            ofolder / f"results_output.csv",
            results_output[alg_call_id].T
        )
        np.save(
            ofolder / f"learning_rates.npy",
            lr_output[alg_call_id]   
        )
        np.save(
            ofolder / f"rewards.npy",
            rewards_output[alg_call_id]   
        )
    df = pd.DataFrame(results_output.mean(1).T)
    df_std = pd.DataFrame(results_output.std(1).T)
    df.columns = alg_calls_name
    df.columns = df.columns.str.replace("_16turb", "")
    df_std.columns = alg_calls_name
    df_std.columns = df_std.columns.str.replace("_16turb", "")
    fig, ax = plt.subplots()
    df.plot(ax=ax)
    for alg in df.columns:
        ax.fill_between(df.index, df[alg] - df_std[alg], df[alg] + df_std[alg], alpha=0.5)
    plt.grid()
    plt.legend(loc="lower right")
    plt.savefig("xp_comp.png")
    np.save("xp", results_output)
    plt.show()
    print("OK")