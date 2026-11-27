"""Read the parts of a PX4 ULog that Kestrel uses.

Everything comes back as plain numpy arrays on a shared time base in seconds
from the start of the log, in PX4's local NED frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyulog import ULog

TOPICS = [
    "sensor_combined",
    "vehicle_local_position",
    "vehicle_gps_position",
    "sensor_gps",
    "vehicle_attitude",
    "actuator_outputs",
    "vehicle_status",
    "vehicle_air_data",
]


@dataclass
class Flight:
    name: str
    # IMU, body frame
    imu_t: np.ndarray
    gyro: np.ndarray  # rad/s
    accel: np.ndarray  # m/s^2, specific force
    # PX4's own EKF estimate, local NED (our reference "truth" with GPS on)
    pos_t: np.ndarray
    pos: np.ndarray  # m
    vel: np.ndarray  # m/s
    # attitude quaternion [w, x, y, z]
    att_t: np.ndarray
    q: np.ndarray
    # motor outputs, PWM or normalized depending on the airframe
    out_t: np.ndarray
    outputs: np.ndarray
    # barometric altitude, m (empty if the log has none)
    baro_t: np.ndarray
    baro_alt: np.ndarray

    @property
    def duration(self) -> float:
        return float(self.pos_t[-1] - self.pos_t[0])


def _field(data, name: str) -> np.ndarray:
    return np.asarray(data.data[name], dtype=float)


def _topic(ulog: ULog, name: str):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == 0:
            return d
    return None


def load(path: str | Path) -> Flight:
    ulog = ULog(str(path), TOPICS)
    t0 = ulog.start_timestamp

    def t(d) -> np.ndarray:
        return (_field(d, "timestamp") - t0) * 1e-6

    imu = _topic(ulog, "sensor_combined")
    lp = _topic(ulog, "vehicle_local_position")
    att = _topic(ulog, "vehicle_attitude")
    out = _topic(ulog, "actuator_outputs")
    if imu is None or lp is None or att is None:
        raise ValueError(f"{path}: missing IMU, local position or attitude")

    gyro = np.stack([_field(imu, f"gyro_rad[{i}]") for i in range(3)], axis=1)
    accel = np.stack([_field(imu, f"accelerometer_m_s2[{i}]") for i in range(3)], axis=1)
    pos = np.stack([_field(lp, k) for k in ("x", "y", "z")], axis=1)
    vel = np.stack([_field(lp, k) for k in ("vx", "vy", "vz")], axis=1)
    q = np.stack([_field(att, f"q[{i}]") for i in range(4)], axis=1)
    if out is not None:
        n = sum(1 for k in out.data if k.startswith("output["))
        outputs = np.stack([_field(out, f"output[{i}]") for i in range(min(n, 8))], axis=1)
        out_t = t(out)
    else:
        outputs, out_t = np.zeros((0, 4)), np.zeros(0)

    air = _topic(ulog, "vehicle_air_data")
    if air is not None and "baro_alt_meter" in air.data:
        baro_t, baro_alt = t(air), _field(air, "baro_alt_meter")
    else:
        baro_t, baro_alt = np.zeros(0), np.zeros(0)

    return Flight(
        name=Path(path).stem,
        imu_t=t(imu),
        gyro=gyro,
        accel=accel,
        pos_t=t(lp),
        pos=pos,
        vel=vel,
        att_t=t(att),
        q=q,
        out_t=out_t,
        outputs=outputs,
        baro_t=baro_t,
        baro_alt=baro_alt,
    )
