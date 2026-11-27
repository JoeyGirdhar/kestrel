"""Chart the GPS outage replay: drift after 10, 30 and 60 s without GPS."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
rows = json.loads((out / "gps_outage.json").read_text())
checks = ["10.0", "30.0", "60.0"]
variants = [("imu_only", "IMU only", "#9aa3ad"), ("imu_baro", "IMU + baro", "#c9a227"), ("kestrel", "Kestrel (IMU + baro + flow)", "#2f6fdb")]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 4.5))
width = 0.26
rng = np.random.default_rng(0)
for j, (key, label, color) in enumerate(variants):
    for i, c in enumerate(checks):
        vals = np.array([r[key][c] for r in rows])
        x = i + (j - 1) * width
        ax.scatter(x + rng.uniform(-0.07, 0.07, len(vals)), vals, s=10, color=color, alpha=0.45, zorder=2)
        ax.plot([x - 0.1, x + 0.1], [np.median(vals)] * 2, color=color, lw=3, zorder=3,
                label=label if i == 0 else None)
ax.set_yscale("log")
ax.set_xticks(range(len(checks)))
ax.set_xticklabels([f"{float(c):.0f} s" for c in checks])
ax.set_xlabel("time since GPS was lost")
ax.set_ylabel("horizontal position error (m)")
ax.set_title(f"{len(rows)} real PX4 flights, replayed with GPS cut out", loc="left")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(out / "gps_outage.png", dpi=160)
print("saved", out / "gps_outage.png")
