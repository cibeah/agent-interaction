import numpy as np
import matplotlib.pyplot as plt


AIR_DENSITY = 1.225
D = 126
AREA = np.pi * (D/2)**2
VELOCITY = 12
RECOVERY_LENGTH = 5*D

def get_levels(graph):
    nodes = np.arange(graph.shape[0])
    levels = np.zeros(graph.shape[0])
    n = np.where(graph.sum(1) == 0)[0]

    for i in nodes:
        nodes_in = np.argwhere(graph[:,n])[:,0]
        if nodes_in.size ==  0:
            break
        levels[nodes_in] = i+1
        n = nodes_in
    return levels

def track_paths(graph):
    nodes = np.arange(graph.shape[0])
    groups = graph.astype(bool).astype(int)
    for i in nodes:
        n = nodes[groups[i].astype(bool)]
        for _ in nodes:
            next_n = np.union1d(n, np.where(groups[n])[-1])
            if (next_n == n).all():
                groups[i, n] = 1
                break
            n = next_n
    groups = (groups.astype(bool) | (groups.astype(bool).T > 0)).astype(int)
    groups = groups + np.eye(groups.shape[0])
    return groups



def get_interaction_graph(cx, cy):
    """
    Assuming orthogonal wind (phi = 0 deg) always
    """
    N = len(cx)
    adj_matrix = np.zeros((N,N))
    
    for i in range(N):
        for j in range(N):
            r = D/2 + 0.1 * np.abs(cx[i] - cx[j])
            if (cx[i] < cx[j]) and (np.abs(cy[i] - cy[j]) < r):
                adj_matrix[i,j] = np.sqrt((cx[i] - cx[j])**2 + (cy[i] - cy[j])**2)
    return adj_matrix

def get_turbine_power(yaw, velocity, return_downu=False, p=2):
    """
    return_downu = return downstream velocity
    p: yawing correction factor
    """
    yawr = np.radians(yaw)
    a = np.cos(yawr)/3
    # a = 1/3
    #cp = 4*a*(np.cos(yaw)-a)**2
    cp = 0.7*4*a*(1-a)**2
    #print(cp)
    correction = np.cos(yawr)**p # power is constant to be experimentally determined
    power = cp * 1/2 * AIR_DENSITY * AREA * velocity**3 * correction
    downu = (1 - 2/3*np.cos(yawr*2)) * velocity # (1- 2a) in the model
    if return_downu:
        return power, downu
    return power

def get_powers(yaws, velocity=VELOCITY, interactions="first_turbine", interaction_graph=None):

    # store power output and downstream velocity for free stream conditions
    output = np.concatenate(
            get_turbine_power(np.array(yaws)[:, None], velocity, return_downu=True),
            1   
        )
        
    if interactions is not None:
        assert interactions in ["first_turbine", "all"]
        assert (
            interaction_graph is not None, 
            "Need interaction graph if interactions are not None"
        )
        assert interaction_graph.shape[0] == len(yaws)

        # filter out turbines that are not influenced by anyone
        # because they will keep their initial power outputs
        # keep influenced turbines to retrieve their velocities
        
        entered_nodes = np.where(interaction_graph.max(0) > 0)[0]
        if interactions == "first_turbine":
            graph = interaction_graph.copy()
            graph[graph==0] = np.inf
            first_turbines = graph[:, entered_nodes].argmin(0)
            distances = graph[first_turbines, entered_nodes]
            velocities = np.clip(
                output[first_turbines, 1] + \
                    distances / 2e3 * velocity, 0, velocity
            )
            output[entered_nodes, 0] = get_turbine_power(
                np.array(yaws)[entered_nodes], 
                velocities
            )
        else:
            for idturb in entered_nodes:
                idxturbines = np.where(interaction_graph[:, idturb])[0]
                distance = np.min(interaction_graph[idxturbines, idturb])
                decrease_ratio = 1 - np.sqrt(
                    np.sum((1 - output[idxturbines, 1]/velocity)**2)
                )
                velturb = velocity*decrease_ratio
                output[idturb, 0] = get_turbine_power(
                    yaws[idturb], 
                    np.clip(velturb + distance / 2e3 * velocity, 0, velocity)
                )
    return output[:, 0]

def plot_environment(agents):
    fig, ax = plt.subplots(figsize=(5,2))
    for agent in agents:
        ax.scatter(agent[0], agent[1])
        ax.set_xlim((0,np.max([a[0] for a in agents])+200))
    plt.show()