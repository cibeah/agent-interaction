import numpy as np
from tqdm import tqdm

def run_mqlearning(
        agents, local_states, actions, s0, get_power_fn, num_episodes=1, 
        num_iter=100, discount=0.75, epsilon=0.1, lr=0.1,
        return_history=False, partial_obs=True, lr_exponents=1,
        get_output_fn=None, explo="boltzmann", tau_boltzmann=1,
        gain=10
    ):

    """
    single agent qlearning
    partial_obs: partial observation of the state (use local state for each agent)
    lr_exponents: float or np.ndarray of size: # of agents
    """

    num_agents = len(agents)
    num_states = local_states.shape[0]
    num_actions = actions.shape[0]
    state_lb, state_ub = np.min(local_states), np.max(local_states)
    if not isinstance(lr_exponents, np.ndarray):
        lr_exponents = np.ones(num_agents)*lr_exponents

    if partial_obs:
        states = local_states[:,None]
    else:
        states = np.concatenate([
            np.tile(np.repeat(local_states, num_states**(num_agents - 1 - i)), num_states**(i))[:,None]
            for i in range(num_agents)
        ], 1)
    states_id = np.arange(states.shape[0])
    lookup_id = dict(zip([tuple(s) for s in states], states_id))

    # qvalues = {i: np.zeros((states.shape[0],actions.shape[0]), dtype=float) for i in range(num_agents)}
    qvalues = {i: np.random.randn(states.shape[0],actions.shape[0]) for i in range(num_agents)}
    num_visits = {i: np.zeros((states.shape[0],actions.shape[0]), dtype=float) for i in range(num_agents)}
    last_visits = {i: np.ones((states.shape[0],actions.shape[0]), dtype=float) for i in range(num_agents)}
    policies = {i: np.zeros((states.shape[0]), dtype=float) for i in range(num_agents)}

    next_states = np.zeros_like(s0, dtype=float)
    history = [{"state": [], "power": [], "reward": [], "learning_rates": [], "totalreward": [], "qvals": []} for _ in range(num_episodes)]
    action_sequence = {i: [] for i in range(num_agents)}

    for k in range(num_episodes):
        current_states = s0
        init_p  = get_power_fn(current_states)
        history[k]["state"].append(current_states.copy())
        history[k]["power"].append(get_output_fn(current_states)[0])

        print("Initialization:", current_states)
        next_states = np.zeros_like(current_states, dtype=float)
        for n in tqdm(range(num_iter)):
            old_power = get_power_fn(current_states)
            old_total = get_output_fn(current_states)[0]
            for i in range(num_agents):
                local_state = current_states[i]
                s = np.atleast_1d(local_state if partial_obs else current_states)
                qvalsi = qvalues[i][lookup_id[tuple(s)]]
                if explo == "greedy":
                    if np.random.random() < epsilon:
                        a = np.random.choice(actions)
                    else:
                        argmax = np.where(qvalsi ==  np.max(qvalsi))[0]
                        a = actions[np.random.choice(argmax)]
                    if i==0:
                        history[k]["qvals"].append(qvalsi)
                else:
                    distrib = np.exp(qvalsi/tau_boltzmann)
                    distrib = distrib / distrib.sum()
                    a = actions[np.random.choice(np.arange(num_actions), p=distrib)]
                    if i==0:
                        history[k]["qvals"].append(qvalsi)

                new_local_state = local_state + a
                next_states[i] = np.clip(new_local_state, state_lb, state_ub)
                action_sequence[i].append(a)

            new_power = get_power_fn(next_states)
            reward = new_power/1e7 + np.sign(new_power - old_power)

            output = get_output_fn(next_states)
            totalreward = output/1e7 + np.sign(output[0]-old_total)

            # log state and power evolution
            history[k]["state"].append(next_states.copy())
            history[k]["power"].append(output[0])
            history[k]["reward"].append(reward)
            history[k]["totalreward"].append(totalreward)

            history_lrs = []
            for i in range(num_agents):
                s = np.atleast_1d(current_states[i] if partial_obs else current_states)
                new_s = np.atleast_1d(next_states[i]) if partial_obs else next_states
                a = action_sequence[i][-1]
                a_id = np.where(actions==a)[0]

                num_visits[i][lookup_id[tuple(s)], a_id] += 1
                last_visit = last_visits[i][lookup_id[tuple(s)], a_id]
                if n == 0:
                    alpha = 1
                else:
                    alpha = (np.log(n+1) - np.log(last_visit))/(n+1-last_visit)
                    alpha = gain*(alpha + 1/num_visits[i][lookup_id[tuple(s)], a_id])
                alpha = alpha ** lr_exponents[i]
                history_lrs.append(float(alpha))
                id_new = lookup_id[tuple(new_s)]
                qvalsi_new = qvalues[i][id_new]
                distrib_new = np.exp(qvalsi_new/tau_boltzmann)
                distrib_new = distrib_new / distrib_new.sum()
                qvalues[i][lookup_id[tuple(s)], a_id] = (1 - alpha) * qvalues[i][lookup_id[tuple(s)], a_id] \
                    + alpha * (reward[i] + discount * qvalsi_new@distrib_new)
                current_states[i] = next_states[i]
                last_visits[i][lookup_id[tuple(s)], a_id] = n+1
            history[k]["learning_rates"].append(history_lrs)


    # Extract policies
    for i in range(num_agents):
        for s in states:
            s = np.atleast_1d(s)
            action_values = qvalues[i][lookup_id[tuple(s)]]
            policies[i][lookup_id[tuple(s)]] = actions[np.argmax(action_values)]
        
    if return_history:
        return policies, qvalues, current_states, new_power, history
    return policies, qvalues, current_states, new_power
