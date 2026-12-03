"""Fly the Elodin sim over many real routes with GPS cut at random times.

Each run takes a different real PX4 flight, starts 20 s into its airborne
part, cuts GPS for 60 s at a random time between 15 s and 40 s, and records
how far each drone got from where the real drone actually flew.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.px4log import load  # noqa: E402
from kestrel.replay import track_from_flight  # noqa: E402
from kestrel.run import fly, params_for, segment  # noqa: E402

OUTAGE, SECONDS, START = 60.0, 120.0, 20.0
data = Path(sys.argv[1] if len(sys.argv) > 1 else "../kestrel-data/px4")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out")
n_max = int(sys.argv[3]) if len(sys.argv) > 3 else 24
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

rows = []
for f in sorted(data.glob("*.ulg")):
    if len(rows) >= n_max:
        break
    try:
        fl = load(f)
        if np.median(np.diff(fl.imu_t)) > 0.02:
            continue
        track = track_from_flight(fl)
        if track.duration < START + SECONDS + 1:
            continue
        gps_off = float(rng.uniform(15.0, 40.0))
        res = fly(segment(track, START, SECONDS), params_for(len(rows), gps_off, OUTAGE), SECONDS)
    except Exception as e:  # noqa: BLE001
        print(f"{f.stem[:8]} skipped: {e}")
        continue
    res["gps_off_s"] = gps_off
    rows.append(res)
    print(
        f"{res['route']} vmax {res['speed_max']:5.1f} m/s  GPS off at {gps_off:4.1f} s  "
        f"kestrel {res['kestrel_path_max']:6.1f} m   imu+baro {res['imu_only_path_max']:6.1f} m"
    )

(out / "campaign.json").write_text(json.dumps(rows, indent=1))
k = np.array([r["kestrel_path_max"] for r in rows])
b = np.array([r["imu_only_path_max"] for r in rows])
print(f"\n{len(rows)} routes, worst distance from the real flight during a {OUTAGE:.0f} s outage:")
print(f"  kestrel   median {np.median(k):6.1f} m  worst {k.max():6.1f} m  within 10 m: {np.sum(k <= 10)}/{len(k)}")
print(f"  imu+baro  median {np.median(b):6.1f} m  worst {b.max():6.1f} m  within 10 m: {np.sum(b <= 10)}/{len(b)}")
