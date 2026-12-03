"""Chart the 24-route campaign: worst distance from the real flight per route."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
rows = sorted(json.loads((out / "campaign.json").read_text()), key=lambda r: r["imu_only_path_max"])
k = np.array([r["kestrel_path_max"] for r in rows])
b = np.array([r["imu_only_path_max"] for r in rows])

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 4.6))
x = np.arange(len(rows))
for i in x:
    ax.plot([i, i], [k[i], b[i]], color="#d5d9de", lw=1.5, zorder=1)
ax.scatter(x, b, color="#f39c34", s=34, zorder=2, label=f"IMU + baro  (median {np.median(b):.0f} m)")
ax.scatter(x, k, color="#2f6fdb", s=34, zorder=3, label=f"Kestrel  (median {np.median(k):.1f} m)")
ax.axhline(10, color="#999", lw=0.8, ls="--")
ax.text(len(rows) - 0.5, 11, "10 m", color="#777", ha="right", fontsize=9)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([r["route"] for r in rows], rotation=60, fontsize=7)
ax.set_xlabel("real PX4 route (sorted)")
ax.set_ylabel("worst distance from the real flight (m)")
ax.set_title("24 real routes in the Elodin sim, GPS cut for 60 s at a random time", loc="left")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(out / "campaign.png", dpi=160)
print("saved", out / "campaign.png")
