"""Serve a run to the Elodin editor.

    python scripts/serve.py <log.ulg> run 0.0.0.0:2240
then open the editor at that address.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.px4log import load  # noqa: E402
from kestrel.replay import track_from_flight  # noqa: E402
from kestrel.schematic import build as build_schematic  # noqa: E402
from kestrel.sim import RATE_HZ, Params, build  # noqa: E402

log = Path(sys.argv.pop(1))
seconds, start = 120.0, 30.0
track = track_from_flight(load(log))
i0 = int(start / track.dt)
track.pos, track.vel, track.q = track.pos[i0:], track.vel[i0:], track.q[i0:]

seg = track.pos[: int(seconds / track.dt)]
lo, hi = seg.min(axis=0), seg.max(axis=0)
world, system = build(track, Params(), center=(lo + hi) / 2)
world.schematic(build_schematic(float(max(hi[:2] - lo[:2]) + 220.0)), "kestrel.kdl")
world.run(system, simulation_rate=RATE_HZ, max_ticks=int(seconds * RATE_HZ), generate_real_time=True)
