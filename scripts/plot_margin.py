"""Chart the elodin monte-carlo margin campaign: every run, worst drift vs jamming time."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
rows = [json.loads(p.read_text()) for p in sorted((out / "mc_runs").glob("*.json"))]
t = np.array([r["outage_s"] for r in rows])
k = np.array([r["kestrel_path_max"] for r in rows])
b = np.array([r["baro_path_max"] for r in rows])

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.scatter(t, b, s=22, color="#f39c34", alpha=0.85, label=f"IMU + baro: {np.sum(b <= 10)}/{len(b)} within 10 m")
ax.scatter(t, k, s=22, color="#2f6fdb", alpha=0.9, label=f"Kestrel: {np.sum(k <= 10)}/{len(k)} within 10 m")
ax.axhline(10, color="#888", lw=1, ls="--")
ax.text(t.max(), 11.5, "10 m", color="#666", ha="right", fontsize=9)
ax.set_yscale("log")
ax.set_xlabel("how long GPS was jammed (s)")
ax.set_ylabel("worst distance from the real flight (m)")
ax.set_title(f"elodin monte-carlo: {len(rows)} runs on Elodin's EDU-450 stack over 12 real PX4 routes", loc="left", fontsize=11)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(out / "margin.png", dpi=160)
print("saved", out / "margin.png", "| kestrel median", round(float(np.median(k)), 1), "baro median", round(float(np.median(b)), 1))
