"""Turn a real PX4 flight into a reference flight Kestrel can fly and be compared against.

PX4 logs in local NED; the sim works in a local ENU frame (x east, y north,
z up). The track starts at the first airborne moment and is resampled to a
fixed rate so a JAX system can index it, both as the route Kestrel flies
and as the ghost of what the real drone actually did.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .px4log import Flight


@dataclass
class Track:
    name: str
    dt: float
    pos: np.ndarray  # (n, 3) ENU, m
    vel: np.ndarray  # (n, 3) ENU, m/s
    q: np.ndarray  # (n, 4) body to ENU, [x, y, z, w] for Elodin

    @property
    def duration(self) -> float:
        return self.dt * (len(self.pos) - 1)


# NED -> ENU swaps x/y and flips z.
_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
# PX4 body is FRD; Elodin/ENU convention here is FLU.
_FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])


def _quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) -> quaternions [x, y, z, w]."""
    tr = np.trace(m, axis1=1, axis2=2)
    w = np.sqrt(np.maximum(0.0, 1.0 + tr)) / 2.0
    x = np.sqrt(np.maximum(0.0, 1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])) / 2.0
    y = np.sqrt(np.maximum(0.0, 1.0 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2])) / 2.0
    z = np.sqrt(np.maximum(0.0, 1.0 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2])) / 2.0
    x = np.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    y = np.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    z = np.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    q = np.stack([x, y, z, w], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def track_from_flight(fl: Flight, rate_hz: float = 50.0, min_alt: float = 3.0) -> Track:
    from .sysid import quat_to_rot

    alt = -fl.pos[:, 2]
    airborne = np.where(alt > min_alt)[0]
    if len(airborne) == 0:
        raise ValueError(f"{fl.name} never climbs above {min_alt} m")
    t0, t1 = fl.pos_t[airborne[0]], fl.pos_t[airborne[-1]]
    t = np.arange(t0, t1, 1.0 / rate_hz)

    def resample(tt, v):
        return np.stack([np.interp(t, tt, v[:, i]) for i in range(v.shape[1])], axis=1)

    pos = resample(fl.pos_t, fl.pos) @ _NED_TO_ENU.T
    vel = resample(fl.pos_t, fl.vel) @ _NED_TO_ENU.T
    pos[:, :2] -= pos[0, :2]  # start the track over the origin
    r_ned = quat_to_rot(resample(fl.att_t, fl.q))
    r_enu = _NED_TO_ENU @ r_ned @ _FRD_TO_FLU
    return Track(name=fl.name, dt=1.0 / rate_hz, pos=pos, vel=vel, q=_quat_from_matrix(r_enu))
