"""Score one run: did Kestrel stay within 10 m of the real flight while GPS was jammed?"""

import json
import math

RADIUS_M = 10.0


def _f(value, default=float("nan")):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def post_run(ctx):
    try:
        with open(ctx.run_dir + "/result.json") as f:
            r = json.load(f)
    except (OSError, json.JSONDecodeError):
        r = {}
    k = _f(r.get("kestrel_path_max"))
    b = _f(r.get("baro_path_max"))
    valid = math.isfinite(k) and math.isfinite(b)
    return {
        "outage_s": _f(r.get("outage_s")),
        "kestrel_path_max": k,
        "baro_path_max": b,
        "kestrel_crashed": _f(r.get("kestrel_min_alt"), 1.0) <= 0.05,
        "baro_crashed": _f(r.get("baro_min_alt"), 1.0) <= 0.05,
        "valid": valid,
        "pass": valid and k <= RADIUS_M,
    }
