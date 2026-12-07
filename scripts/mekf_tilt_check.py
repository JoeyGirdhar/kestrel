"""How far off is the example MEKF's tilt in maneuvering flight? (python scripts/mekf_tilt_check.py <log.ulg>)"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from kestrel.flight import build, FlightParams, RATE_HZ
from kestrel.px4log import load
from kestrel.replay import track_from_flight
from kestrel.run import segment
tr = segment(track_from_flight(load(sys.argv[1])), 30, 90)
w, s = build(tr, FlightParams(gps_off_s=25, gps_on_s=85), 90)
ex = w.build(s, simulation_rate=RATE_HZ); ex.run(int(90 * RATE_HZ), show_progress=False)
n = ["imu_only.attitude_estimate", "imu_only.world_pos", "imu_only.sim_time", "kestrel.attitude_estimate", "kestrel.world_pos"]
df = ex.history(n)
def arr(k): return np.stack([np.asarray(r.to_numpy()) for r in df[k]])
t = arr("imu_only.sim_time")[:, 0]
def tilt_err(qe, pos):
    # angle between estimated and true body z axes
    def zaxis(q):
        x, y, z, w_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return np.stack([2*(x*z+w_*y), 2*(y*z-w_*x), 1-2*(x*x+y*y)], 1)
    a, b = zaxis(qe), zaxis(pos[:, :4])
    return np.degrees(np.arccos(np.clip(np.sum(a*b, 1), -1, 1)))
for name in ("imu_only", "kestrel"):
    e = tilt_err(arr(f"{name}.attitude_estimate"), arr(f"{name}.world_pos"))
    m = (t > 5) & (t < 25)
    print(f"{name}: MEKF tilt error with GPS (5-25 s): median {np.median(e[m]):.2f} deg, 95th {np.percentile(e[m],95):.2f} deg")
print("drift from a constant 0.5 deg tilt error over 60 s: %.0f m" % (0.5 * 9.81 * np.radians(0.5) * 60**2))
