"""Serve Kestrel on Elodin's drone stack to the editor.

    ELODIN_ASSETS=assets python scripts/flight_serve.py <log.ulg> run 0.0.0.0:2240
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.flight import RATE_HZ, FlightParams, build  # noqa: E402
from kestrel.px4log import load  # noqa: E402
from kestrel.replay import track_from_flight  # noqa: E402
from kestrel.run import segment  # noqa: E402
from kestrel.schematic import build as build_schematic  # noqa: E402

log = Path(sys.argv.pop(1))
seconds, start = 120.0, 30.0
track = segment(track_from_flight(load(log)), start, seconds)
lo, hi = track.pos.min(axis=0), track.pos.max(axis=0)
world, system = build(track, FlightParams(), seconds, center=(lo + hi) / 2)
world.schematic(build_schematic(float(max(hi[:2] - lo[:2]) + 220.0), rotors=True), "kestrel.kdl")
world.run(system, simulation_rate=RATE_HZ, max_ticks=int(seconds * RATE_HZ), generate_real_time=True)
