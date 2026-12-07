"""Campaign report: how long can GPS be jammed before Kestrel leaves the 10 m box?

Pass rates are reported per band of jamming duration with exact
(Clopper-Pearson) 95 % intervals, so a 12/12 band reads as "at least 74 %",
not "100 %". Failed and invalid runs are counted, never dropped.
"""

import json
import math
from pathlib import Path

RADIUS_M = 10.0
BANDS = [(10, 40), (40, 70), (70, 100), (100, 130), (130, 150)]


def _betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b) by continued fraction (stdlib only)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _betainc(b, a, 1 - x)
    f, c, d = 1.0, 1.0, 0.0
    for i in range(200):
        m = i // 2
        if i == 0:
            num = 1.0
        elif i % 2 == 0:
            num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + num / (c if abs(c) > 1e-300 else 1e-300)
        f *= c * d
        if abs(c * d - 1.0) < 1e-12:
            break
    return math.exp(lbeta) * (f - 1.0) / a


def _beta_quantile(p, a, b):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson(k, n, conf=0.95):
    if n == 0:
        return (float("nan"), float("nan"))
    alpha = 1 - conf
    lo = 0.0 if k == 0 else _beta_quantile(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta_quantile(1 - alpha / 2, k + 1, n - k)
    return lo, hi


def _runs(out_dir: Path):
    rows = []
    for rj in sorted(out_dir.glob("runs/*/result.json")):
        try:
            rows.append(json.loads(rj.read_text()))
        except (OSError, json.JSONDecodeError):
            rows.append({})
    return rows


def post_campaign(ctx):
    out_dir = Path(ctx.out_dir)
    rows = _runs(out_dir)
    valid = [r for r in rows if "kestrel_path_max" in r and "baro_path_max" in r]
    lines = [f"Kestrel GPS-jamming margin: {len(valid)} valid runs of {len(rows)}, pass = within {RADIUS_M:.0f} m of the real flight while jammed", ""]
    lines.append(f"{'jammed for':>12s} | {'Kestrel':>28s} | {'IMU + baro':>28s}")
    bands = []
    for lo, hi in BANDS:
        band = [r for r in valid if lo <= float(r["outage_s"]) < hi]
        n = len(band)
        k = sum(float(r["kestrel_path_max"]) <= RADIUS_M for r in band)
        b = sum(float(r["baro_path_max"]) <= RADIUS_M for r in band)
        klo, khi = clopper_pearson(k, n)
        blo, bhi = clopper_pearson(b, n)
        bands.append({"outage_s": [lo, hi], "n": n, "kestrel_pass": k, "kestrel_ci95": [klo, khi], "baro_pass": b, "baro_ci95": [blo, bhi]})
        lines.append(
            f"{lo:>4d}-{hi:<4d} s  | {k:>3d}/{n:<3d} ({100 * klo:5.1f}-{100 * khi:5.1f} %) | {b:>3d}/{n:<3d} ({100 * blo:5.1f}-{100 * bhi:5.1f} %)"
        )
    # The margin: the longest jamming band whose 95 % lower bound is still >= 90 %.
    margin = None
    for band in bands:
        if band["n"] and band["kestrel_ci95"][0] >= 0.90:
            margin = band["outage_s"][1]
        else:
            break
    lines.append("")
    lines.append(
        f"Margin: Kestrel holds {RADIUS_M:.0f} m with >= 90 % probability (95 % confidence) for jamming up to {margin} s"
        if margin
        else "Margin: no band clears >= 90 % at 95 % confidence; more runs per band needed to claim one"
    )
    (out_dir / "margin.txt").write_text("\n".join(lines) + "\n")
    (out_dir / "margin.json").write_text(json.dumps({"radius_m": RADIUS_M, "bands": bands, "margin_s": margin}, indent=1))
    print("\n".join(lines))
    return {"margin_s": margin if margin is not None else 0.0, "valid_runs": len(valid), "runs": len(rows)}
