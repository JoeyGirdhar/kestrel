"""Fly a route headless and print how each drone did with and without GPS."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.px4log import load  # noqa: E402
from kestrel.replay import track_from_flight  # noqa: E402
from kestrel.sim import RATE_HZ, Params, build  # noqa: E402

log = Path(sys.argv[1])
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
start = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0

track = track_from_flight(load(log))
i0 = int(start / track.dt)
track.pos, track.vel, track.q = track.pos[i0:], track.vel[i0:], track.q[i0:]
p = Params()
world, system = build(track, p)
ex = world.build(system, simulation_rate=RATE_HZ)
ex.run(int(seconds * RATE_HZ), show_progress=False)

names = ["kestrel.sim_time", "kestrel.nav_error", "kestrel.path_error", "imu_only.nav_error", "imu_only.path_error", "kestrel.gps_ok"]
df = ex.history(names)
col = {n: np.asarray(df[n].to_numpy()).reshape(len(df), -1)[:, 0] for n in names}
t = col["kestrel.sim_time"]
for label, (a, b) in {"with GPS": (5, p.gps_off_s), "GPS lost": (p.gps_off_s, p.gps_on_s), "GPS back": (p.gps_on_s + 10, seconds)}.items():
    m = (t >= a) & (t < b)
    print(
        f"{label:9s} kestrel nav {col['kestrel.nav_error'][m].max():6.1f} m path {col['kestrel.path_error'][m].max():6.1f} m"
        f" | imu_only nav {col['imu_only.nav_error'][m].max():6.1f} m path {col['imu_only.path_error'][m].max():6.1f} m"
    )
