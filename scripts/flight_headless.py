"""Fly a real route on Elodin's drone stack, headless, and summarize."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.flight import RATE_HZ, FlightParams, build  # noqa: E402
from kestrel.px4log import load  # noqa: E402
from kestrel.run import segment  # noqa: E402
from kestrel.replay import track_from_flight  # noqa: E402

log = Path(sys.argv[1])
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
start = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
p = FlightParams()
track = segment(track_from_flight(load(log)), start, seconds)
world, system = build(track, p, seconds)
ex = world.build(system, simulation_rate=RATE_HZ)
ex.run(int(seconds * RATE_HZ), show_progress=False)
names = ["kestrel.sim_time", "kestrel.path_error", "kestrel.nav_error", "imu_only.path_error", "imu_only.nav_error", "kestrel.throttle_cmd"]
df = ex.history(names)
col = {n: np.asarray(df[n].to_numpy()).reshape(len(df), -1)[:, 0] for n in names}
t = col["kestrel.sim_time"]
for label, (a, b) in {"with GPS": (5, p.gps_off_s), "GPS lost": (p.gps_off_s, p.gps_on_s), "GPS back": (p.gps_on_s + 10, seconds)}.items():
    m = (t >= a) & (t < b)
    if m.any():
        print(f"{label:9s} kestrel path {col['kestrel.path_error'][m].max():6.1f} m nav {col['kestrel.nav_error'][m].max():6.1f}"
              f" | imu_only path {col['imu_only.path_error'][m].max():6.1f} m nav {col['imu_only.nav_error'][m].max():6.1f}")
print("throttle range", col["kestrel.throttle_cmd"].min().round(3), col["kestrel.throttle_cmd"].max().round(3))
