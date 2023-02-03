import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import (
    get_interaction_graph,
    get_power, 
    get_turbine_power,
    plot_environment
)

Cx = [10, 410, 810]
Cy = [0, 0, 0]

# Create agents
agents = [
    np.array([x,y, 0]) for (x,y) in zip(Cx, Cy)
]
num_agents = len(agents)
yaw_lb = -40
yaw_ub = 40
actions = np.array([-1,0,1])
yaws = [-30,0,0]

# plot_environment(agents)

interaction_graph = get_interaction_graph(Cx, Cy)
for inter in [None, "first_turbine", "all"]: 

    # plot function
    fig, ax = plt.subplots()
    x = np.arange(yaw_lb, yaw_ub)
    x1, x2 = np.meshgrid(x,x)
    coords = np.stack((x1,x2))
    allyaws = coords.reshape(2,-1).T
    allpowers = np.zeros((allyaws.shape[0],), dtype=float)
    for i, iyaws in enumerate(allyaws):
        allpowers[i] = get_power(np.concatenate([iyaws, [0]]), velocity=8, interactions=inter, interaction_graph=interaction_graph)
    powers = allpowers.reshape((coords.shape[1:]))
    x1max, x2max = np.where(powers == powers.max())
    ax.contourf(x1,x2,powers, levels=50)
    # plt.show()
    plt.title(f"Max Power {powers.max()} \n Reached at y0={x[x1max]}, y1={x[x2max]}")
    plt.savefig(f"img/contour_{inter}.png")
print("Stop")