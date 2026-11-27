"""Quick survey of the downloaded PX4 logs: what each one has and how much it moves."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kestrel.px4log import load  # noqa: E402

data = Path(sys.argv[1] if len(sys.argv) > 1 else "../kestrel-data/px4")
print(f"{'log':10s} {'dur s':>6s} {'imu Hz':>7s} {'span m':>7s} {'max v':>6s} {'climb m':>7s} {'motors':>6s}")
for f in sorted(data.glob("*.ulg")):
    try:
        fl = load(f)
    except Exception as e:  # noqa: BLE001
        print(f"{f.stem[:8]:10s} skipped: {e}")
        continue
    hz = 1.0 / np.median(np.diff(fl.imu_t))
    span = np.ptp(fl.pos[:, :2], axis=0).max()
    vmax = np.linalg.norm(fl.vel[:, :2], axis=1).max()
    climb = -fl.pos[:, 2].min()
    print(f"{f.stem[:8]:10s} {fl.duration:6.0f} {hz:7.0f} {span:7.0f} {vmax:6.1f} {climb:7.1f} {fl.outputs.shape[1]:6d}")
