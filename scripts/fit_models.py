"""Fit a quadrotor model to every downloaded log and save the results."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.px4log import load  # noqa: E402
from kestrel.sysid import fit  # noqa: E402

data = Path(sys.argv[1] if len(sys.argv) > 1 else "../kestrel-data/px4")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out")
out.mkdir(exist_ok=True)

models = []
print(f"{'log':10s} {'gyro':>7s} {'accel':>6s} {'drag k':>7s} {'r2':>5s} {'T/W':>5s} {'vmax':>5s} {'tilt':>5s}")
for f in sorted(data.glob("*.ulg")):
    try:
        m = fit(load(f))
    except Exception as e:  # noqa: BLE001
        print(f"{f.stem[:8]:10s} skipped: {e}")
        continue
    models.append(m.to_dict())
    print(
        f"{f.stem[:8]:10s} {m.gyro_noise:7.4f} {m.accel_noise:6.3f} {m.drag_k:7.3f} {m.drag_r2:5.2f} "
        f"{m.max_thrust_g:5.2f} {m.max_speed:5.1f} {m.max_tilt_deg:5.1f}"
    )
(out / "models.json").write_text(json.dumps(models, indent=1))
print(f"{len(models)} models -> {out / 'models.json'}")
