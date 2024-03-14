import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_qlearning(
        agents, local_states, actions, s0, get_power_fn, num_episodes=1, 
        num_iter=100, discount=0.75, epsilon=0.1, alpha=0.1,
        exploration_phase_len=100, inerty=0.5, tolerance=0,
        return_history=False, partial_obs=False
    ):
    """
        single agent qlearning
        partial_obs: partial observation of the state (use local state for each agent)
    """
    num_agents = len(agents)
    num_states = local_states.shape[0]
    state_lb, state_ub = np.min(local_states), np.max(local_states)
    if partial_obs:
        states = local_states[:,None]
    else:
        states = np.concatenate([
            np.tile(np.repeat(local_states, num_states**(num_agents - 1 - i)), num_states**(i))[:,None]
            for i in range(num_agents)
        ], 1)
    states_id = np.arange(states.shape[0])
    lookup_id = dict(zip([tuple(s) for s in states], states_id))
    # lookup_id = dict(zip(states, states_id))


    # qvalues = {i: np.zeros((states.shape[0],actions.shape[0]), dtype=float) for i in range(num_agents)}
    qvalues = {
        i: np.random.random(size=states.shape[0]*actions.shape[0]).reshape((states.shape[0],actions.shape[0])) 
        for i in range(num_agents)
    }
    policies = {i: np.random.randint(actions.shape[0], size=states.shape[0]) for i in range(num_agents)}
    # policies = {i: np.zeros_like(states, dtype=float) for i in range(num_agents)}
    # qvalues_explo = {i: np.zeros((states.shape[0],actions.shape[0]), dtype=float) for i in range(num_agents)}

    # Initialize random policy !
    history = [{"state": [], "power": [], "reward": []} for _ in range(num_episodes)]
    action_sequence = {i: [] for i in range(num_agents)}
    reward_sequence = []
    iterations = 0

    for k in range(num_episodes):
        current_states = s0
        history[k]["state"].append(current_states.copy())
        history[k]["power"].append(get_power_fn(current_states))

        print("Initialization:", current_states)
        next_states = np.zeros_like(current_states, dtype=float)
        while iterations < num_iter:
            for n in range(exploration_phase_len):
                old_power = get_power_fn(current_states)
                for i in range(num_agents):
                    local_state = current_states[i]
                    s = np.atleast_1d(local_state if partial_obs else current_states)
                    qvalsi = qvalues[i][lookup_id[tuple(s)]]
                    if np.random.random() < epsilon:
                        a = np.random.choice(actions)
                    else:
                        a = actions[policies[i][lookup_id[tuple(s)]]]
                    new_local_state = local_state + a
                    next_states[i] = np.clip(new_local_state, state_lb, state_ub)
                    action_sequence[i].append(a)
                
                iterations +=1
                new_power = get_power_fn(next_states)
                reward = np.sign(new_power - old_power)

                # log state and power evolution
                history[k]["state"].append(next_states.copy())
                history[k]["power"].append(new_power)
                history[k]["reward"].append(reward)

                for i in range(num_agents):
                    s = np.atleast_1d(current_states[i] if partial_obs else current_states)
                    new_s = np.atleast_1d(next_states[i] if partial_obs else next_states)
                    a = action_sequence[i][-1]
                    a_id = np.where(actions==a)[0]

                    qvalues[i][lookup_id[tuple(s)], a_id] = (1 - alpha) * qvalues[i][lookup_id[tuple(s)], a_id] \
                        + alpha * (reward + discount * np.max(qvalues[i][lookup_id[tuple(new_s)]]))
                    current_states[i] = next_states[i]

            for i in range(num_agents):
                # Update policy
                threshold = qvalues[i].max(1) - tolerance
                test = qvalues[i] > threshold[:, None]
                optim_test = test[np.arange(test.shape[0]), policies[i]]

                if optim_test.mean() < 1 and (np.random.random() > inerty):
                    new_policy = np.zeros(states.shape[0], dtype=int)
                    for ids in range(new_policy.shape[0]):
                        new_a = np.random.choice(actions[test[ids]])
                        new_policy[ids] = np.where(actions==new_a)[0]
                        # new_policy[ids] = np.random.choice(actions[test[ids]]) + 1
                    policies[i] = new_policy

            # Reset Q-values
            # qvalues = {
            #     i: np.random.random(size=states.shape[0]*actions.shape[0]).reshape((states.shape[0],actions.shape[0])) 
            #     for i in range(num_agents)
            # }
    if return_history:
        return policies, qvalues, current_states, new_power, history        
    return policies, qvalues, current_states, new_power
