import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

alg_calls_name = [
    "IQL_16turb_desc_0_100trials_20e3",
    "MQL_16turb_desc_0_100trials_20e3",
    "NetworkMQL_16turb_desc_0_100trials_20e3",
    "OutNetworkMQL_16turb_desc_0_100trials_20e3"
    # "IQL_16turb_baseline_desc_0",
    # "MQL_16turb_desc_0",
    # "NetworkMQL_16turb_desc_0",
]
legends = ["LQL", "MQL", "NetworkMQL", "OutNetworkMQL"]

alg_results = []
for algname in alg_calls_name:
    path = Path("data") / algname / "results_output.csv"
    results = np.loadtxt(path)
    alg_results.append(results.T)

results_output = np.stack(alg_results, -1)

df = pd.DataFrame(results_output.mean(0))
df_std = pd.DataFrame(results_output.std(0))
df.columns = alg_calls_name
df.columns = df.columns.str.replace("_16turb", "")
df_std.columns = alg_calls_name
df_std.columns = df_std.columns.str.replace("_16turb", "")
fig, ax = plt.subplots()
# df.plot(ax=ax)
# for alg in df.columns:
#     ax.fill_between(df.index, df[alg] - df_std[alg], df[alg] + df_std[alg], alpha=0.5)
for i,alg in enumerate(df.columns):
    ax.errorbar(df.index[::(100+i)], df[alg][::(100+i)], df_std[alg][::(100+i)], 
                alpha=0.5, label=legends[i])
plt.grid()
plt.legend(loc="lower right")
# plt.savefig("xp.png")
# np.save("xp", results_output)
plt.show()

