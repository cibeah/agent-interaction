import numpy as np
import matplotlib.pyplot as plt
import floris
from floris.tools import FlorisInterface
from floris.tools.optimization.yaw_optimization.yaw_optimizer_sr import YawOptimizationSR


import numpy as np
import pandas as pd

Cx = [10, 410, 810]
Cy = [0, 0, 0]

# Create agents
num_agents = len(Cx)
yaw_lb = -40
yaw_ub = 40

fi = FlorisInterface("../benchmark/configs/dlayout_gch.yaml")
fi.reinitialize(
    layout=(Cx, Cy),
    wind_directions=[270],
    wind_speeds=[12]
)

# Compute values for the whole space
x = np.arange(0, yaw_ub+1) # symmetric hyp so only look at positive yaws
x1, x2, x3 = np.meshgrid(x,x,x)
coords = np.stack((x1,x2,x3))
allyaws = coords.reshape(num_agents,-1).T
powers = np.zeros(coords.shape[1:] + (coords.shape[0],))
for i, iyaws in enumerate(allyaws):
    fi.reinitialize(
        layout=(Cx, Cy),
        wind_directions=[270],
        wind_speeds=[12]
    )
    fi.calculate_wake(yaw_angles=iyaws[None, None, :].astype(float))
    powers[tuple(iyaws)] = fi.get_turbine_powers()

np.savetxt("data/floris_powers_all_2.txt", powers.flatten())

# x = np.arange(0, yaw_ub+1)
# numbins = x.shape[0]
# allpowers = np.loadtxt("data/floris_powers_all.txt").reshape((numbins,numbins,numbins,3))

# allpowers = allpowers[:21, :21, :21]
powers = allpowers.sum(-1)
best_replies = [ powers.argmax(j) for j in range(num_agents)]
for bp in best_replies:
    print("Optimal Yaw Range", (bp.min(), bp.max()))
    print("Dominant policy:", bp.min() == bp.max())
print("Done")

# fig, axes = plt.subplots(ncols=2, nrows=2)
# # 1st and 3rd blocked at 0 ,0:
# axes = axes.flatten()
# # allpowers = allpowers[:21, :21, :21]

# # ps = [
# #     allpowers[0,:,0,:], allpowers[-1,:,0,:], allpowers[0,:,-1,:], allpowers[-1,:,-1,:]
# # ]
# ps = [
#     allpowers[:,0,0,:], allpowers[:,-1,0,:], allpowers[:, 0, -1,:], allpowers[:,-1, -1,:]
# ]

# for ax, p in zip(axes, ps):
#     for i in range(num_agents):
#         ax.plot(p[:, i])
#     ax.plot(p.sum(-1))
#     maxyaw = p.sum(-1).argmax()
#     ax.vlines(maxyaw, 0, 9e6)

# plt.show()



#Optimization

# yaw_opt = YawOptimizationSR(
#     fi=fi,
#     minimum_yaw_angle=-40.0,  # Allowable yaw angles lower bound
#     maximum_yaw_angle=40.0,  # Allowable yaw angles upper bound
#     Ny_passes=[10, 8],
#     exclude_downstream_turbines=True,
#     exploit_layout_symmetry=False,
# )

# start = time.perf_counter()
# df_opt = yaw_opt.optimize()
# end = time.perf_counter()
# walltime = end - start
# print("Optimal yaws:", df_opt["yaw_angles_opt"][0])
# print(f"Optimization wall time: {walltime:.3f} s")