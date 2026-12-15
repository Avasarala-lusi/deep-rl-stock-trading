"""Compare every recorded run with its baseline. Reads results/runs.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = Path(__file__).parent
FINAL = "20260430_001722"
PERIODS = {"normal": "2018–19\nnormal", "covid": "2020–21\nCOVID", "bear": "2022–23\nbear", "ai_bull": "2024–25\nAI bull"}
PANELS = [
    ("One stock: ending value vs holding NVDA", "nvda_return%", {"ddqn": ("DDQN", "#2a6fdb"), "ppo": ("PPO", "#1a9e6b"), "td3": ("TD3", "#8a4fd3")}),
    ("Three stocks: ending value vs equal weight", "equal_weight_return%", {"ppo_multi": ("PPO", "#1a9e6b"), "td3_multi": ("TD3", "#8a4fd3"), "sac_multi": ("SAC", "#d9482b")}),
]

runs = pd.read_csv(HERE.parent / "results" / "runs.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, (title, baseline, agents) in zip(axes, PANELS):
    ax.axhline(1, color="#555", lw=1)
    for k, (agent, (label, color)) in enumerate(agents.items()):
        for i, period in enumerate(PERIODS):
            rows = runs[(runs["window"] == period) & runs[f"{agent}_return%"].notna()]
            ratio = (1 + rows[f"{agent}_return%"] / 100) / (1 + rows[baseline] / 100)
            final = rows["run_id"] == FINAL
            x = i + (k - 1) * 0.22
            ax.scatter([x] * int((~final).sum()), ratio[~final], s=26, facecolors="none", edgecolors=color, lw=1)
            ax.scatter([x], ratio[final], s=60, color=color, label=label if i == 0 else None, zorder=3)
    ax.set_xticks(range(len(PERIODS)), PERIODS.values())
    ax.set_yscale("log")
    ax.set_ylim(0.33, 2)
    ax.set_yticks([0.5, 0.75, 1, 1.25, 1.5])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
fig.text(0.01, 0.01, "Above 1× beats the baseline. Filled: final run. Hollow: earlier runs while the design was changing.", fontsize=9, color="#444")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(HERE / "summary.png", dpi=200)
