#!/usr/bin/env python3
"""Kestrel GPS-jamming margin campaign for `elodin monte-carlo`.

Each run flies one real PX4 route on Elodin's EDU-450 stack (kestrel/flight.py),
jams GPS at `gps_off_s` for `outage_s`, and reports the worst distance from
where the real drone flew while GPS was jammed, for Kestrel (flow + baro
fallback) and for the same drone on IMU + baro. The metrics are latched inside
the sim (`outage_max`) and read once at the last tick.

    elodin monte-carlo run campaign/main.py --campaign campaign/campaign.toml \\
        --spec campaign/spec.toml --out out/mc
"""

import os
import sys
from pathlib import Path

import elodin as el

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kestrel.flight import RATE_HZ, FlightParams, build  # noqa: E402
from kestrel.px4log import load  # noqa: E402
from kestrel.replay import track_from_flight  # noqa: E402
from kestrel.run import segment  # noqa: E402

# Real PX4 routes that stay inside the EDU-450's envelope at thrust/weight 2
# (peak speed up to 12 m/s); faster racing-style flights are out of scope.
ROUTES = [
    "0ac1a1e2", "21d1e82b", "28456aea", "2eb92da6", "307107cf", "39e08fbe",
    "5405b887", "614eca70", "88033c41", "8a2a3a6e", "9b3e611b", "af5a46e9",
]
DATA = Path(os.environ.get("KESTREL_DATA", ROOT.parent / "kestrel-data" / "px4"))
START_S = 30.0

PARAMS = el.monte_carlo.params_spec(
    route=el.monte_carlo.Param(float, default=0.0, min=0.0, max=float(len(ROUTES))),
    outage_s=el.monte_carlo.Param(float, default=60.0, min=5.0, max=180.0),
    gps_off_s=el.monte_carlo.Param(float, default=20.0, min=15.0, max=40.0),
    noise_seed=el.monte_carlo.Param(float, default=3.0, min=0.0, max=1.0e6),
)
params = el.monte_carlo.params(PARAMS)
route = ROUTES[min(int(float(params.get("route", 0.0))), len(ROUTES) - 1)]
outage = float(params.get("outage_s", 60.0))
gps_off = float(params.get("gps_off_s", 20.0))
seed = int(float(params.get("noise_seed", 3.0)))
seconds = gps_off + outage + 3.0

log = next(DATA.glob(f"{route}*.ulg"))
track = segment(track_from_flight(load(log)), START_S, seconds)
fp = FlightParams(gps_off_s=gps_off, gps_on_s=gps_off + outage, seed=seed)
world, system = build(track, fp, seconds)
max_ticks = int(seconds * RATE_HZ)


def post_step(tick: int, ctx: el.StepContext) -> None:
    if tick < max_ticks - 1:
        return
    k = ctx.read_component("kestrel.outage_max")
    b = ctx.read_component("imu_only.outage_max")
    el.monte_carlo.result(
        route=route,
        outage_s=outage,
        gps_off_s=gps_off,
        kestrel_path_max=float(k[0]),
        kestrel_nav_max=float(k[1]),
        kestrel_min_alt=float(k[2]),
        baro_path_max=float(b[0]),
        baro_nav_max=float(b[1]),
        baro_min_alt=float(b[2]),
    )


world.run(
    system,
    simulation_rate=RATE_HZ,
    max_ticks=max_ticks,
    db_path=params.db_path or os.environ.get("ELODIN_DB_PATH"),
    post_step=post_step,
    interactive=False,
)
