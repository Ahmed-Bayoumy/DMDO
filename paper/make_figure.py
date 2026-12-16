"""Figure of the JOSS paper, from the recorded regression traces in tests/golden/traces (no optimization is run).

    python paper/make_figure.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TRACES = os.path.join(HERE, "..", "tests", "golden", "traces")
CASES = {
  "basic_poll": "Basic, OMADS poll",
  "sellar_scipy": "Sellar, SLSQP",
  "sellar_poll": "Sellar, OMADS poll",
  "sellar_mads": "Sellar, OMADS MADS",
  "speed_reducer_scipy": "Speed reducer, SLSQP",
  "gp_mads": "Geometric programming, OMADS MADS",
}
COLORS = ["#1d3557", "#2a9d8f", "#c99a06", "#e76f51", "#6d597a", "#457b9d"]

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
for color, (name, label) in zip(COLORS, CASES.items()):
  with open(os.path.join(TRACES, f"{name}.json")) as fh:
    q = np.asarray(json.load(fh)["qmax_history"], dtype=float)
  ax.semilogy(np.arange(len(q)), q, color=color, linewidth=1.6, label=label)
ax.axhline(1e-3, color="#888888", linestyle="--", linewidth=0.8)
ax.set_xlabel("outer iteration")
ax.set_ylabel(r"max. inconsistency $\|\mathbf{q}\|_\infty$")
ax.grid(True, which="major", color="#d9d9d9", linewidth=0.6)
for side in ("top", "right"):
  ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "consistency.png"), facecolor="white")
