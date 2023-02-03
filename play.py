import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.sl_qlearning import run_qlearning
from src.dec_qlearning import run_qlearning as run_dec_qlearning
from src.utils import (
    get_interaction_graph,
    get_levels,
    get_powers, 
    get_turbine_power,
    plot_environment,
    track_paths
)

# 3 turbines
Cx = [10, 1*400+10, 2*400+10]
Cy = [0, 0, 0]

# 16 turbines
layout_x = [0.8915,0.8915,0.8915,2.0886,2.0891,2.0882,3.2857,3.2853,3.2853,3.2853,3.2857,4.4824,4.4824,4.4824,4.4828,4.4819]
layout_y = [5.1693,3.7432,2.3172,5.1687,3.7435,2.3180,6.5941,5.1694,3.7434,2.3173,0.8922,6.5949,5.1688,3.7428,2.3176,0.8921]
Cx = [x*1e3 for x in layout_x]
Cy = [y*1e3 for y in layout_y]
assert len(Cx) == len(Cy)

# Create agents
agents = [
    np.array([x,y, 0]) for (x,y) in zip(Cx, Cy)
]
num_agents = len(agents)
yaw_lb = -40
yaw_ub = 40
interaction_graph = get_interaction_graph(Cx, Cy)
velocity = 8

num_trials = 10 #00
num_iter = int(1e4)
discrete_step = 1
states = np.arange(yaw_lb, yaw_ub+1, discrete_step)
actions = np.array([-1,0,1]) * discrete_step
optimal_states = np.array([0,0,0]) 
# interaction_type = None
# interaction_type = "first_turbine"
interaction_type = "all"
interaction_graph_cycle = get_interaction_graph(
    [10] + list((Cx[-1] - Cx[-2]) + np.array(Cx)),
    [0] + Cy
)
levels = get_levels(interaction_graph)
learning_rates_expo = np.linspace(0.8, 1, int(levels.max()+1))
groups = track_paths(interaction_graph)

def get_power_fn(yaws):
    total = sum(get_powers(
        yaws, velocity=velocity, interactions=interaction_type, interaction_graph=interaction_graph
    ))
    return np.ones_like(yaws)*total

def get_power_decompo(yaws):
    powers = get_powers(
        yaws, velocity=velocity, interactions=interaction_type, interaction_graph=interaction_graph
    )
    return np.sum(np.tile(powers, (yaws.shape[0],1))*groups,1)

def get_power_fn_cycle(yaws):
    # fictitious supplementary turbine
    yaws = [yaws[-1]] + list(yaws)
    powers = get_powers(
        yaws, velocity=velocity, interactions=interaction_type, interaction_graph=interaction_graph_cycle
    )
    return sum(powers[1:])

solutions = {
    None: 4866116.910693918,
    "first_turbine": get_power_fn([yaw_ub] * (num_agents-1) + [0]),# 3635980.4418548094,
    "all": get_power_fn([yaw_ub] * (num_agents-1) + [0]), #3502918.431797631
}

alg_calls_fn = [
    lambda initial_state: run_qlearning(
            agents, local_states=states, actions=actions, s0=initial_state.copy(),
            get_power_fn=get_power_decompo, discount=0.75, epsilon = 0.2, lr = 0.1, 
            num_episodes=1, num_iter=num_iter, return_history=True, partial_obs=True,
            lr_exponents=1,
            # lr_exponents=learning_rates_expo[levels.astype(int)],
            get_output_fn=get_power_fn
    ),
    # lambda initial_state: run_dec_qlearning(
    #         agents, local_states=states, actions=actions, s0=initial_state.copy(),
    #         get_power_fn=get_power_fn, discount=0.75, epsilon = 0.2, alpha = 0.1, 
    #         num_episodes=1, num_iter=num_iter, exploration_phase_len=50, 
    #         inerty=0.5, tolerance=0.1, return_history=True, partial_obs=True
    #     )
]

alg_calls_name = [
    # "IQL_16turb_TSlr_0.5"
    "IQL_16turb_fixed_decompo"
    # "IQL_FTinter_PO", #"Independent Q-learning",
    # "DQL_FTinter_PO", #Exploration Phase Q-learning"
]

num_alg = len(alg_calls_fn)
results_error = np.zeros((num_trials, num_iter+1, num_alg))
results_output = np.zeros((num_trials, num_iter+1, num_alg))
epsilon = 1e-2
# criterion = "error"
criterion = "output"

for alg_call_id in range(num_alg):
    deviations = []
    num_success = []
    success = 0
    for i in range(num_trials):
        initial_state = np.random.choice(states, num_agents) 
        policies, qvalues, last_yaws, last_power, history = alg_calls_fn[alg_call_id](initial_state)
        output = np.array(history[0]["power"])
        results_output[i, :,  alg_call_id] =  output
        if criterion == "error":
            errors = (np.abs(output - solutions[interaction_type])/solutions[interaction_type])
            # convergence en proba avec epsilon = 1e-2, 
            # # estimation sur une seule trajectoire en moyennant sur intervalle
            # proba = (pd.DataFrame(errors) < epsilon).rolling(100).mean()
        else: #criterion = output
            #success is simply convergence
            final_val = np.mean(output[-10])
            errors = np.abs(output - final_val)/final_val
        
        error = np.mean(errors[-100])
        deviations.append(error)
        if error < epsilon:
            success += 1
        print("End:", last_yaws, "\n")
        results_error[i, :,  alg_call_id] =  errors
        

    print(f"% Success: {success/num_trials*100} %")
    
    np.savetxt(
        f"data/xp_new_algo/results_error_{alg_calls_name[alg_call_id]}",
         results_error[:,:,alg_call_id]
    )
    np.savetxt(
        f"data/xp_new_algo/results_output_{alg_calls_name[alg_call_id]}.csv",
         results_output[:,:,alg_call_id]
    )
    # plt.hist(deviations)
    # plt.show()
    # results_success[i, alg_call_id] = success
    # results_error[i, alg_call_id] =  np.mean(deviations)

# np.savetxt(f"data/xps/results_error", results_error)

# meilleure estimation proba en moyennant sur les num_trials
fig, ax = plt.subplots(figsize=(15,3))
for alg_call_id in range(num_alg):
    ax.plot(results_error[:, :, alg_call_id].mean(0), label=alg_calls_name[alg_call_id])
    ax.legend()
plt.savefig("img/new_algo/results_error_partialobs.png")

fig, ax = plt.subplots(figsize=(15,3))
for alg_call_id in range(num_alg):
    proba = (pd.DataFrame(results_error[:, :, alg_call_id].T) < epsilon).mean(1)
    ax.plot(proba, label=alg_calls_name[alg_call_id])
    ax.legend()
plt.savefig("img/new_algo/results_convergence_partialobs.png")

# fig, ax = plt.subplots()
# ax.plot(powers_t, label="Single Agent")
# ax.plot(dec_powers_t, label="Exploration Phase")
# ax.set_title("Interaction: None")
# ax.legend()
# plt.savefig("none_comp.png")

pd.DataFrame(results_output.squeeze().T).plot()

print("OK")

# Plot Results !
# fig, axes = plt.subplots(nrows=num_agents, figsize=(20,3))
# for ax, val in zip(axes, qvalues):
#     sns.heatmap(qvalues[val].T, ax=ax, xticklabels=np.arange(yaw_lb, yaw_ub+1), yticklabels=actions)

# fig, axes = plt.subplots(nrows=num_agents, figsize=(10,3))
# for ax, val in zip(axes, policies):
#     ax.plot(np.arange(yaw_lb, yaw_ub+1), policies[val])

plt.show()