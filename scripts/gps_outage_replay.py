"""Replay real PX4 flights through the navigation filter with GPS cut out.

For each log: run the filter on the real IMU with GPS until partway through
the airborne part of the flight, then cut GPS for OUTAGE seconds and compare
the estimate against where the drone actually was (PX4's own GPS-aided
estimate). Three versions of the filter see the same data:

  imu_only   IMU dead reckoning, nothing else
  imu_baro   IMU + the log's real barometer
  kestrel    IMU + barometer + optical flow

The logs have no flow sensor, so flow is synthesized from the logged
velocity with the errors a small flow sensor really has: 0.25 m/s noise, a
scale error of up to +-8 % (flow scales with the rangefinder height, which is
never perfect) and a slow bias of up to 0.1 m/s, both drawn fresh per flight. GPS before the cut is the
logged position plus 1.5 m noise. IMU, attitude and baro are the real samples.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.nav import NavConfig, NavFilter  # noqa: E402
from kestrel.px4log import load  # noqa: E402
from kestrel.sysid import interp, quat_to_rot  # noqa: E402

OUTAGE = 60.0
CHECK = (10.0, 30.0, 60.0)
RATE = 50.0
VARIANTS = {
    "imu_only": NavConfig(use_flow=False, use_baro=False),
    "imu_baro": NavConfig(use_flow=False, use_baro=True),
    "kestrel": NavConfig(use_flow=True, use_baro=True),
}


def run(fl, cfg: NavConfig, rng: np.random.Generator):
    alt = -fl.pos[:, 2]
    up = np.where(alt > 3.0)[0]
    t_air0, t_air1 = fl.pos_t[up[0]], fl.pos_t[up[-1]]
    if t_air1 - t_air0 < OUTAGE + 40.0:
        raise ValueError("airborne stretch too short")
    t_cut = t_air0 + 0.4 * (t_air1 - t_air0 - OUTAGE)
    t = np.arange(t_air0, t_cut + OUTAGE + 1.0, 1.0 / RATE)

    # Average the 250 Hz IMU down to the filter rate.
    width = max(1, int(round((1.0 / RATE) / np.median(np.diff(fl.imu_t)))))
    k = np.ones(width) / width
    f_avg = np.stack([np.convolve(fl.accel[:, i], k, mode="same") for i in range(3)], 1)
    f = interp(t, fl.imu_t, f_avg)
    R = quat_to_rot(interp(t, fl.att_t, fl.q))
    p_true = interp(t, fl.pos_t, fl.pos)
    v_true = interp(t, fl.pos_t, fl.vel)
    has_baro = len(fl.baro_t) > 10
    if has_baro:
        baro = np.interp(t, fl.baro_t, fl.baro_alt)
        baro_down = -(baro - baro[0]) + p_true[0, 2]  # tie the baro datum to the start

    flow_scale = 1.0 + rng.uniform(-0.08, 0.08)
    flow_bias = rng.uniform(-0.1, 0.1, 2)
    nf = NavFilter(cfg, p_true[0] + rng.normal(0, 1.5, 3), v_true[0])
    dt = 1.0 / RATE
    errs = {}
    for i in range(1, len(t)):
        nf.predict(f[i], R[i], dt)
        if t[i] < t_cut:
            if i % 10 == 0:  # 5 Hz GPS
                nf.gps(p_true[i] + rng.normal(0, 1.5, 3))
        if i % 5 == 0:  # 10 Hz aiding
            nf.flow(flow_scale * v_true[i, :2] + flow_bias + rng.normal(0, 0.25, 2))
            if has_baro:
                nf.baro(baro_down[i])
        since = t[i] - t_cut
        for c in CHECK:
            if c not in errs and since >= c:
                errs[c] = float(np.linalg.norm(nf.pos[:2] - p_true[i, :2]))
    return errs


def main():
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "../kestrel-data/px4")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "out")
    out.mkdir(exist_ok=True)
    rows = []
    for fpath in sorted(data.glob("*.ulg")):
        try:
            fl = load(fpath)
            if np.median(np.diff(fl.imu_t)) > 0.02:
                raise ValueError("IMU logged too slowly")
            row = {"log": fl.name[:8]}
            for name, cfg in VARIANTS.items():
                row[name] = run(fl, cfg, np.random.default_rng(1))
        except Exception as e:  # noqa: BLE001
            print(f"{fpath.stem[:8]} skipped: {e}")
            continue
        rows.append(row)
        print(
            row["log"],
            "  ".join(f"{n}: " + "/".join(f"{row[n][c]:.0f}" for c in CHECK) for n in VARIANTS),
        )
    (out / "gps_outage.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows)} flights, horizontal error (m) after {CHECK} s without GPS, median:")
    for n in VARIANTS:
        med = [np.median([r[n][c] for r in rows]) for c in CHECK]
        print(f"  {n:9s} " + "  ".join(f"{c:.0f}s {m:7.1f}" for c, m in zip(CHECK, med)))


if __name__ == "__main__":
    main()
