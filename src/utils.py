import heapq

import numpy as np
import matplotlib.pyplot as plt


AIR_DENSITY = 1.225
D = 126
AREA = np.pi * (D/2)**2
VELOCITY = 12
RECOVERY_LENGTH = 5*D

def plot_farm_graph(graph, cx, cy, levels=None):
    fig, ax = plt.subplots()
    edges = np.argwhere(graph)
    marker_size = (np.array(cx).max() - np.array(cx).min())/20
    for i in range(edges.shape[0]):
        ax.arrow(cx[edges[i][0]], cy[edges[i][0]], 
            cx[edges[i][1]]-cx[edges[i][0]], 
            cy[edges[i][1]]-cy[edges[i][0]],
            width=0.001, head_width=0.1,
            length_includes_head=True, 
            alpha=0.8, color="grey")
    ax.scatter(cx, cy, marker="o", c="black", s=marker_size)
    for i in range(len(cx)):
        ax.annotate(str(i), (cx[i]-8-int(i>9)*50, cy[i]-5), color="white")
        if levels is not None:
            annot_coords = cx[i]-30, cy[i]-30
            ax.scatter(cx[i]+int(levels[i]>9)*30, annot_coords[1]+8, c="purple",
                       s=marker_size, marker="s", alpha=0.85)
            ax.annotate(str(levels[i]), annot_coords, color="white")
    return fig

def get_tree_levels(graph, roots=None):
    nodes = np.arange(graph.shape[0])
    levels = np.zeros(graph.shape[0], dtype=int)
    n = roots if roots is not None else np.where(graph.sum(0) == 0)[0]
    for i in nodes:
     # Get out-neighbors
        next_nodes = np.argwhere(graph[n,:])[:,1]
        if next_nodes.size ==  0:
            break
        levels[next_nodes] = i+1
        n = next_nodes
    return levels

def get_optimal_dag_levels(graph):

    ## Get distance to root
    distance_to_root = get_tree_levels(graph)

    ## Retrieve constraint sets
    leaves = np.where(graph.sum(1) == 0)[0]
    sets = []
    for leaf in leaves:
        nodes_to_process = [leaf]
        ancestors = []
        visited = np.zeros(graph.shape[0], dtype=bool)
        while len(nodes_to_process) > 0:
            # Pop first node
            n = nodes_to_process[0]
            nodes_to_process = nodes_to_process[1:]
            in_nodes = np.argwhere(graph[:,n])[:,0]
            for in_node in in_nodes:
                if not visited[in_node]:
                    ancestors.append(in_node)
                    nodes_to_process.append(in_node)
                    visited[in_node] = True
        sets.append(ancestors+[leaf])

    # Assign levels
    levels = np.ones(graph.shape[0], dtype=int) * np.inf
    heap = []
    for node in range(graph.shape[0]):
        heapq.heappush(heap, (distance_to_root[node], node))
    while len(heap) > 0:
        _, node = heapq.heappop(heap)
        parents = np.argwhere(graph[:,node])[:,0]
        level = max(levels[parents]) +1 if len(parents) > 0 else 0
        # Identify constraint set
        levels_set = set()
        for node_set in sets:
            if node in node_set:
                for other in node_set:
                    if levels[other] != np.inf:
                        levels_set.add(levels[other])
                while level in levels_set:
                    level += 1
        levels[node] = level
    return levels.astype(int)

def get_dag_levels(graph):
    ## FORWARD
    # Will be used to give priority in queue
    # Nodes closer to the root will be given slower rates
    # Easier to validate contraction hypothesis for 
    # faster agents, but not necessary for convergence
    distance_to_root = get_tree_levels(graph)

    ## BACKWARD
    levels = np.ones(graph.shape[0], dtype=int) * np.inf
    leaves = np.where(graph.sum(1) == 0)[0]
    for leaf in leaves:
        nodes_to_process = [leaf]
        ancestors = []
        ancestor_levels = []
        visited = np.zeros(graph.shape[0], dtype=bool)
        while len(nodes_to_process) > 0:
            # Pop first node
            n = nodes_to_process[0]
            nodes_to_process = nodes_to_process[1:]
            in_nodes = np.argwhere(graph[:,n])[:,0]
            for in_node in in_nodes:
                if not visited[in_node]:
                    heapq.heappush(ancestors, (distance_to_root[in_node], in_node))
                    if levels[in_node] < np.inf:
                        ancestor_levels.append(levels[in_node])
                    nodes_to_process.append(in_node)
                    visited[in_node] = True
        while len(ancestors) > 0:
            _, ancestor = heapq.heappop(ancestors)
            if levels[ancestor] == np.inf:
                # If parents exist, they must have been processed already 
                # because they are also ancestors, and they have lower priority
                parents = np.argwhere(graph[:,ancestor])[:,0]
                new_level = max(levels[parents]) +1 if len(parents) > 0 else 0
                while new_level in ancestor_levels:
                    new_level += 1
                levels[ancestor] = new_level
                ancestor_levels.append(new_level)
        levels[leaf] = max(ancestor_levels) + 1
    return levels.astype(int)

def longpath_routine(graph, roots=None):

    ## Init
    levels = np.zeros(graph.shape[0], dtype=int)
    if roots is None:
        roots = np.where(graph.sum(0) == 0)[0]
    # Process root by root
    for root in roots:
        nodes_to_process = [root]
        while len(nodes_to_process) > 0:
            # Pop first node
            n = nodes_to_process[0]
            nodes_to_process = nodes_to_process[1:]
            # Get out-neighbors
            out_nodes = np.argwhere(graph[n,:])[:,0]
            for out_node in out_nodes:
                nodes_to_process.append(out_node)
                levels[out_node] += levels[n] + 1          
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