import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from .utils import (
    get_interaction_graph,
    get_power, 
    get_turbine_power,
    plot_environment
)

class SimpleMultiTurbines():
    def __init__(self, agents, states, actions, s0, get_power_fn, num_episodes=1, 
        num_iter=100, discount=0.75, epsilon=0.1, alpha=0.1,
        exploration_phase_len=100, inerty=0.5, tolerance=0,
        return_history=False) -> None:
        pass