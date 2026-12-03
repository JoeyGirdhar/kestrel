from dataclasses import replace

import numpy as np

from kestrel.replay import Track
from kestrel.run import fly
from kestrel.sim import RATE_HZ, Params, build


def racetrack(seconds=40.0, dt=0.02):
    """Synthetic route: a 10 m/s level circle at 25 m, as a replayable track."""
    t = np.arange(0.0, seconds, dt)
    w = 10.0 / 60.0
    pos = np.stack([60 * np.cos(w * t), 60 * np.sin(w * t), np.full_like(t, 25.0)], 1)
    vel = np.stack([-10 * np.sin(w * t), 10 * np.cos(w * t), np.zeros_like(t)], 1)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
    return Track(name="synthetic", dt=dt, pos=pos, vel=vel, q=q)


def test_ghost_replays_the_track_exactly():
    track = racetrack()
    world, system = build(track, Params())
    ex = world.build(system, simulation_rate=RATE_HZ)
    ex.run(int(10 * RATE_HZ), show_progress=False)
    df = ex.history(["real.world_pos", "kestrel.sim_time"])
    pos = np.stack([np.asarray(r.to_numpy()) for r in df["real.world_pos"]])[:, 4:]
    t = np.asarray(df["kestrel.sim_time"].to_numpy()).reshape(-1)
    i = int(np.argmin(np.abs(t - 5.0)))
    assert np.allclose(pos[i], track.pos[int(round(t[i] / track.dt))], atol=0.5)


def test_flow_keeps_kestrel_on_route_through_gps_loss():
    track = racetrack()
    res = fly(track, replace(Params(), gps_off_s=8.0, gps_on_s=33.0), seconds=35.0)
    assert res["kestrel_path_max"] < 10.0
    assert res["imu_only_path_max"] > 2 * res["kestrel_path_max"]
