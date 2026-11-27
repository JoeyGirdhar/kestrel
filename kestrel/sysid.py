"""Fit the pieces of a quadrotor model that a PX4 log can actually pin down.

* IMU noise: gyro and accel spread while the vehicle sits still before takeoff.
* Rotor drag: a quadrotor's body x/y specific force is mostly drag, roughly
  linear in body-frame velocity (a_bxy = -k v_bxy), so k comes from a least
  squares fit over the airborne part of the flight.
* Thrust headroom: the largest upward specific force the motors produced.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .px4log import Flight

G = 9.80665


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """[w, x, y, z] (PX4, body to NED) -> rotation matrices, shape (n, 3, 3)."""
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def interp(t_new: np.ndarray, t: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t_new, t, v[:, i]) for i in range(v.shape[1])], axis=1)


@dataclass
class QuadModel:
    log: str
    gyro_noise: float  # rad/s, 1 sigma per axis
    accel_noise: float  # m/s^2, 1 sigma per axis
    drag_k: float  # 1/s, body x/y rotor drag
    drag_r2: float
    max_thrust_g: float  # largest upward specific force, in g
    max_speed: float  # m/s, horizontal, as flown
    max_tilt_deg: float

    def to_dict(self) -> dict:
        return asdict(self)


def stationary_window(fl: Flight, seconds: float = 4.0) -> np.ndarray:
    """IMU samples from the quietest stretch before the vehicle starts moving."""
    speed = np.linalg.norm(fl.vel, axis=1)
    moving = fl.pos_t[np.argmax(speed > 0.3)] if np.any(speed > 0.3) else fl.pos_t[-1]
    idx = np.where(fl.imu_t < moving - 1.0)[0]
    if len(idx) < 50:
        raise ValueError("no stationary stretch before takeoff")
    acc_mag = np.linalg.norm(fl.accel[idx], axis=1)
    n = int(seconds / np.median(np.diff(fl.imu_t)))
    best, best_var = idx[:n], np.inf
    for s in range(0, max(1, len(idx) - n), max(1, n // 4)):
        w = idx[s : s + n]
        v = acc_mag[s : s + n].var() + np.linalg.norm(fl.gyro[w], axis=1).var()
        if v < best_var:
            best, best_var = w, v
    return best


def fit(fl: Flight) -> QuadModel:
    still = stationary_window(fl)
    gyro_noise = float(np.mean(fl.gyro[still].std(axis=0)))
    accel_noise = float(np.mean(fl.accel[still].std(axis=0)))

    # Airborne, moving samples on the position time base.
    t = fl.pos_t
    airborne = (-fl.pos[:, 2] > 2.0) & (np.linalg.norm(fl.vel[:, :2], axis=1) > 1.0)
    t = t[airborne]
    # Motor vibration swamps the drag signal sample to sample; drag is slow,
    # so compare half-second averages instead.
    width = max(1, int(0.5 / np.median(np.diff(fl.imu_t))))
    kernel = np.ones(width) / width
    smooth = np.stack([np.convolve(fl.accel[:, i], kernel, mode="same") for i in range(3)], axis=1)
    acc = interp(t, fl.imu_t, smooth)
    R = quat_to_rot(interp(t, fl.att_t, fl.q))
    v_body = np.einsum("nji,nj->ni", R, fl.vel[airborne])  # R^T v
    a_xy, v_xy = acc[:, :2].ravel(), v_body[:, :2].ravel()
    k = float(-np.dot(a_xy, v_xy) / np.dot(v_xy, v_xy))
    resid = a_xy + k * v_xy
    r2 = float(1.0 - resid.var() / a_xy.var())

    up = -fl.accel[:, 2]  # body z points down, thrust pushes up
    tilt = np.degrees(np.arccos(np.clip(quat_to_rot(fl.q)[:, 2, 2], -1, 1)))
    return QuadModel(
        log=fl.name,
        gyro_noise=gyro_noise,
        accel_noise=accel_noise,
        drag_k=k,
        drag_r2=r2,
        max_thrust_g=float(np.percentile(up, 99.5) / G),
        max_speed=float(np.linalg.norm(fl.vel[:, :2], axis=1).max()),
        max_tilt_deg=float(np.percentile(tilt, 99.5)),
    )
