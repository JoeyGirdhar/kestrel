from dataclasses import replace

import numpy as np

from kestrel.flight import RATE_HZ, FlightParams, build
from kestrel.replay import Track


def line(seconds=22.0, dt=0.02):
    t = np.arange(0.0, seconds, dt)
    pos = np.stack([5.0 * t, np.zeros_like(t), np.full_like(t, 20.0)], 1)
    vel = np.tile([5.0, 0.0, 0.0], (len(t), 1))
    return Track(name="line", dt=dt, pos=pos, vel=vel, q=np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1)))


def fly(p, seconds):
    world, system = build(line(seconds), p, seconds)
    ex = world.build(system, simulation_rate=RATE_HZ)
    ex.run(int(seconds * RATE_HZ), show_progress=False)
    names = ["kestrel.sim_time", "kestrel.world_pos", "kestrel.path_error", "kestrel.outage_max", "imu_only.outage_max", "kestrel.motor_rotation"]
    df = ex.history(names)
    return {n: np.stack([np.atleast_1d(np.asarray(r.to_numpy() if hasattr(r, "to_numpy") else r)) for r in df[n]]) for n in names}


def test_edu450_holds_the_route_with_gps():
    h = fly(replace(FlightParams(), gps_off_s=1e9, gps_on_s=1e9), 14.0)
    late = h["kestrel.sim_time"][:, 0] > 4.0
    assert np.abs(h["kestrel.world_pos"][late, 6] - 20.0).max() < 2.0  # altitude
    assert h["kestrel.path_error"][late, 0].max() < 4.0
    assert np.all(np.abs(np.diff(h["kestrel.motor_rotation"][:, 0])) > 0)  # propellers spin


def test_flow_fallback_beats_imu_and_baro_while_jammed():
    h = fly(replace(FlightParams(), gps_off_s=6.0, gps_on_s=20.0), 21.0)
    kestrel, baro = h["kestrel.outage_max"][-1], h["imu_only.outage_max"][-1]
    assert kestrel[0] < 8.0
    assert baro[1] > 2 * kestrel[1]  # nav error, IMU + baro vs Kestrel
