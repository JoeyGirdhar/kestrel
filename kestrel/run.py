"""Fly one route headless in Elodin and summarize how each drone did."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .replay import Track
from .sim import RATE_HZ, Params, build


def segment(track: Track, start_s: float, seconds: float) -> Track:
    i0 = int(start_s / track.dt)
    i1 = i0 + int(seconds / track.dt) + 1
    return Track(name=track.name, dt=track.dt, pos=track.pos[i0:i1], vel=track.vel[i0:i1], q=track.q[i0:i1])


def fly(track: Track, p: Params, seconds: float) -> dict:
    world, system = build(track, p)
    ex = world.build(system, simulation_rate=RATE_HZ)
    ex.run(int(seconds * RATE_HZ), show_progress=False)
    names = ["kestrel.sim_time", "kestrel.path_error", "kestrel.nav_error", "imu_only.path_error", "imu_only.nav_error"]
    df = ex.history(names)
    col = {n: np.asarray(df[n].to_numpy()).reshape(len(df), -1)[:, 0] for n in names}
    t = col["kestrel.sim_time"]
    out = (t >= p.gps_off_s) & (t < p.gps_on_s)
    res = {"route": track.name[:8], "outage_s": p.gps_on_s - p.gps_off_s, "speed_max": float(np.linalg.norm(track.vel[:, :2], axis=1).max())}
    for who in ("kestrel", "imu_only"):
        res[f"{who}_path_max"] = float(col[f"{who}.path_error"][out].max())
        res[f"{who}_nav_end"] = float(col[f"{who}.nav_error"][out][-1])
    return res


def params_for(seed: int, gps_off_s: float, outage_s: float) -> Params:
    return replace(Params(), seed=seed, gps_off_s=gps_off_s, gps_on_s=gps_off_s + outage_s)
