"""Navigation filter that keeps going when GPS drops out.

A linear Kalman filter in the local NED frame with state
    x = [position (3), velocity (3), accelerometer bias in body frame (3)].
The attitude is taken as known (PX4 and most autopilots estimate it from the
gyro, accelerometer and magnetometer without GPS), which keeps the filter
linear: the IMU drives the prediction, and whatever aiding is available
corrects it: GPS position, optical-flow horizontal velocity, baro altitude.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665


@dataclass
class NavConfig:
    accel_sigma: float = 0.35  # m/s^2, white noise on the averaged IMU
    bias_walk: float = 0.002  # m/s^2/sqrt(s), accelerometer bias drift
    gps_sigma: float = 1.5  # m
    flow_sigma: float = 0.25  # m/s
    baro_sigma: float = 0.5  # m
    use_flow: bool = True
    use_baro: bool = True


class NavFilter:
    def __init__(self, cfg: NavConfig, p0: np.ndarray, v0: np.ndarray):
        self.cfg = cfg
        self.x = np.concatenate([p0, v0, np.zeros(3)])
        self.P = np.diag([4.0] * 3 + [1.0] * 3 + [0.2**2] * 3)

    @property
    def pos(self) -> np.ndarray:
        return self.x[:3]

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:6]

    def predict(self, f_body: np.ndarray, R: np.ndarray, dt: float) -> None:
        """f_body: averaged specific force (body); R: body to NED rotation."""
        b = self.x[6:]
        a = R @ (f_body - b) + np.array([0.0, 0.0, G])
        self.x[:3] += self.x[3:6] * dt + 0.5 * a * dt * dt
        self.x[3:6] += a * dt
        F = np.eye(9)
        F[:3, 3:6] = np.eye(3) * dt
        F[:3, 6:] = -0.5 * R * dt * dt
        F[3:6, 6:] = -R * dt
        Q = np.zeros((9, 9))
        qa = self.cfg.accel_sigma**2 * dt
        Q[3:6, 3:6] = np.eye(3) * qa
        Q[:3, :3] = np.eye(3) * qa * dt * dt / 3.0
        Q[6:, 6:] = np.eye(3) * self.cfg.bias_walk**2 * dt
        self.P = F @ self.P @ F.T + Q

    def _update(self, H: np.ndarray, z: np.ndarray, r: float) -> None:
        y = z - H @ self.x
        S = H @ self.P @ H.T + np.eye(len(z)) * r * r
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x += K @ y
        self.P = (np.eye(9) - K @ H) @ self.P

    def gps(self, pos: np.ndarray) -> None:
        H = np.zeros((3, 9))
        H[:, :3] = np.eye(3)
        self._update(H, pos, self.cfg.gps_sigma)

    def flow(self, vel_xy: np.ndarray) -> None:
        if not self.cfg.use_flow:
            return
        H = np.zeros((2, 9))
        H[0, 3], H[1, 4] = 1.0, 1.0
        self._update(H, vel_xy, self.cfg.flow_sigma)

    def baro(self, down: float) -> None:
        if not self.cfg.use_baro:
            return
        H = np.zeros((1, 9))
        H[0, 2] = 1.0
        self._update(H, np.array([down]), self.cfg.baro_sigma)
