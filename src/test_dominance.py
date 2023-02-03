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
# yaw_lb = -20
# yaw_ub = 20
yaw_lb = -40
yaw_ub = 40
actions = np.array([-1,0,1])
inter = "all"
# inter = "first_turbine"

# plot_environment(agents)

interaction_graph = get_interaction_graph(Cx, Cy)

# Compute values for the whole space
x = np.arange(0, yaw_ub+1) # symmetric hyp so only look at positive yaws
x1, x2, x3 = np.meshgrid(x,x,x)
coords = np.stack((x1,x2,x3))
allyaws = coords.reshape(num_agents,-1).T
allpowers = np.zeros((allyaws.shape[0],), dtype=float)
powers = np.zeros((coords.shape[1:]))
for i, iyaws in enumerate(allyaws):
    allpowers[i] = get_power(iyaws, velocity=8, interactions=inter, interaction_graph=interaction_graph)
    powers[tuple(iyaws)] = allpowers[i]
best_replies = [ powers.argmax(j) for j in range(num_agents)]
for bp in best_replies:
    print("Optimal Yaw Range", [(bp.min(), bp.max()) for bp in best_replies])
    print("Dominant policy:", bp.min() == bp.max())
print("Done")

# Floris params
# a = 1/3
# D = 126
# u = 12
# r = 1.66
# bdeg = 5
# b = 5/180*np.pi
# ke = 0.065
# M = 1
# # s = 2*ke*(Cx[1]-Cx[0])*1/126#2*ke*distance to turbine*param M / diametre turbine, M=1
# # c = 1/126 #1 / diametre
# p= 1.88
# distance = Cx[1]-Cx[0]
# K = 2*a*(1-a)**2*0.7*1.225*(126/2)**2*np.pi*u**3 # 2a(1-a)^2* eta* rho * A * u^3


# yaws = np.radians(np.arange(0,50))
# m = M/np.cos(r*yaws+b)
# ratio = D/(D+(2*ke*distance*m))**2
# new_u = u*(1-2*a*ratio)
# # diff_new_u = -2*u*a*D*(-2/(D+(2*ke*distance*m))**3)*(2*(D+(2*ke*distance*m)))*(2*ke*distance)*M*(-1/(np.cos(r*yaws+b)**2))*(-np.sin(r*yaws+b)*r)
# diffu2 = (8 * D * M * a * u * ke * distance * r * np.sin(r*yaws+b))
# diffu2 /= (D + 2 * ke * distance * m)**3
# diffu2 /= (np.cos(r*yaws+b)**2)

# diffp = -u**3*2*np.cos(yaws)*np.sin(yaws) + 3*np.cos(0)**2*(new_u**2)

# bound = np.arccos(np.sqrt(2/3*(u**3*np.cos(yaws)*np.sin(yaws))/(new_u**2*diffu2)))
# print(bound)
# p1 = K*u**3*np.cos(yaws)**p

# diffp1 = -2*p*K*np.cos(yaws)**(p-1)*np.sin(yaws)
# # diffp2_cube = 2*a*u*r*s*np.sin(2*(b+r*yaws))/((c*np.cos(b+r*yaws)+s)**3)
# diffp2_cube = -2*a*4*(distance)*ke*D*r*np.tan(b+r*yaws)*M/(np.cos(b+r*yaws)**2)
# diffp2_cube /= (2*distance*ke*M/np.cos(b+r*yaws)+D)**3
# diffp2_chain = 3*(1-2*a*ratio)**2

# fig, axes = plt.subplots(ncols=2, nrows=2)
# axes = axes.flatten()
# axes[0].plot(np.degrees(yaws), p1, label="P1")
# ax = axes[1]
# ax.plot(np.degrees(yaws), diffp1, label="diff P1")
# for yaw2 in np.arange(-20,21, 10):
#     p2 = K*np.cos(np.radians(yaw2))**p*(u*(1-2*a*ratio))**3
#     # diffp2 = K*np.cos(np.radians(yaw2))**p*u**3*diffp2_chain*diffp2_cube
#     diffp2 = np.diff(p2)
#     # axes[0].plot(np.degrees(yaws), p2, label=f"P2 {yaw2}")
#     axes[0].plot(np.degrees(yaws), p2, label=f"P2 {yaw2}")
#     ax.plot(np.degrees(yaws)[1:], diffp2, label=f"diff P2 {yaw2}")
#     axes[2].plot(np.degrees(yaws)[1:], diffp2+diffp1[1:], label=f"Sum {yaw2}")
# plt.legend()
# plt.show()

print("Stop")