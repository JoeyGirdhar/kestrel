"""Kestrel in Elodin: fly a real recorded route and lose GPS partway through.

Three bodies share one world, all in a local ENU frame (x east, y north, z up):

  real      kinematic replay of the PX4 flight the route comes from (the ghost)
  kestrel   flies the same route on IMU + GPS, falling back to flow + baro
  imu_only  same drone and controller with IMU + baro only, like a typical
            drone without a flow sensor

Both simulated drones use the constants fitted from the PX4 logs, the same
noise draws, and the navigation filter from kestrel/nav.py ported to JAX.
GPS drops out for both between `gps_off_s` and `gps_on_s`.

NOTE: no `from __future__ import annotations`; @el.map reads the annotations.
"""

import typing as ty
from dataclasses import dataclass

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

from .replay import Track

RATE_HZ = 100.0
DT = 1.0 / RATE_HZ
G = 9.80665


@dataclass(frozen=True)
class Params:
    mass_kg: float = 1.6
    drag_k: float = 0.30  # 1/s, median rotor drag fitted across the logs
    thrust_to_weight: float = 2.0
    max_tilt_deg: float = 40.0
    attitude_tau_s: float = 0.12
    accel_noise: float = 0.35  # m/s^2, averaged IMU noise
    accel_bias: float = 0.08  # m/s^2 per axis, fixed per drone
    gps_noise: float = 1.5  # m
    flow_noise: float = 0.25  # m/s
    flow_scale_err: float = 0.06
    flow_bias: float = 0.08  # m/s
    baro_noise: float = 0.5  # m
    kp: float = 1.2
    kd: float = 2.2
    gps_off_s: float = 25.0
    gps_on_s: float = 85.0
    seed: int = 3


def vec(name: str, n: int) -> ty.Any:
    return ty.Annotated[jax.Array, el.Component(name, el.ComponentType(el.PrimitiveType.F64, (n,)))]


NavX = vec("nav_x", 9)  # position, velocity, accel bias
NavP = vec("nav_p", 81)
Aiding = vec("aiding", 2)  # [use_flow, use_baro]
Salt = vec("salt", 1)
ThrustDir = vec("thrust_dir", 3)
ThrustAccel = vec("thrust_accel", 1)
GpsOk = vec("gps_ok", 1)
NavError = vec("nav_error", 1)  # estimate vs truth, horizontal
PathError = vec("path_error", 1)  # where the drone is vs where the real drone was
GhostMarker = vec("ghost_marker", 1)
SimTime = vec("sim_time", 1)  # s; history() does not keep every tick, so record time


def _noise(key, tick, salt, shape, sigma):
    k = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(key, tick), salt.astype(jnp.int32)), 7)
    return sigma * jax.random.normal(k, shape)


def _quat_up_to(d):
    """Shortest-arc quaternion [x, y, z, w] taking body +z onto unit vector d."""
    z = jnp.array([0.0, 0.0, 1.0])
    q = jnp.concatenate([jnp.cross(z, d), jnp.array([1.0 + jnp.dot(z, d)])])
    return q / jnp.linalg.norm(q)


def _kf_update(x, P, H, z, r):
    # One row at a time: with independent measurement noise this matches the
    # batch update exactly and needs no matrix inverse.
    for i in range(H.shape[0]):
        h = H[i]
        s = h @ P @ h + r * r
        kgain = P @ h / s
        x = x + kgain * (z[i] - h @ x)
        P = P - jnp.outer(kgain, h @ P)
    return x, P


def build(track: Track, p: Params = Params(), center=None) -> tuple[el.World, el.System]:
    ref_pos = jnp.asarray(track.pos)
    ref_vel = jnp.asarray(track.vel)
    ref_acc = jnp.asarray(np.gradient(track.vel, track.dt, axis=0))
    ref_q = jnp.asarray(track.q)
    n_ref = len(track.pos)
    key = jax.random.PRNGKey(p.seed)
    rng = np.random.default_rng(p.seed)
    bias = jnp.asarray(rng.normal(0.0, p.accel_bias, 3))
    flow_scale = 1.0 + float(rng.uniform(-p.flow_scale_err, p.flow_scale_err))
    flow_bias = jnp.asarray(rng.uniform(-p.flow_bias, p.flow_bias, 2))
    t_max = p.thrust_to_weight * G
    tan_tilt = float(np.tan(np.radians(p.max_tilt_deg)))
    ez = jnp.array([0.0, 0.0, 1.0])

    def ref_at(tick):
        i = jnp.clip((tick * DT / track.dt).astype(jnp.int32), 0, n_ref - 1)
        return ref_pos[i], ref_vel[i], ref_acc[i], ref_q[i]

    @el.system
    def ghost(
        tick: el.Query[el.SimulationTick],
        q: el.Query[GhostMarker, el.WorldPos, el.WorldVel],
    ) -> el.Query[el.WorldPos, el.WorldVel]:
        pos, vel, _, quat = ref_at(tick[0])
        return q.map(
            (el.WorldPos, el.WorldVel),
            lambda _m, _p, _v: (
                el.SpatialTransform(angular=el.Quaternion(quat), linear=pos),
                el.SpatialMotion(linear=vel, angular=jnp.zeros(3)),
            ),
        )

    @el.system
    def flight_software(
        tick: el.Query[el.SimulationTick],
        q: el.Query[el.WorldPos, el.WorldVel, NavX, NavP, Aiding, Salt, ThrustDir, ThrustAccel],
    ) -> el.Query[el.WorldPos, el.WorldVel, NavX, NavP, ThrustDir, ThrustAccel, GpsOk, NavError, PathError, SimTime]:
        k = tick[0]
        t = k * DT
        p_ref, v_ref, a_ref, _ = ref_at(k)
        gps_ok = (t < p.gps_off_s) | (t >= p.gps_on_s)
        gps_tick = (k % 20) == 0  # 5 Hz
        aid_tick = (k % 10) == 0  # 10 Hz

        def update(pos, vel, x, P_flat, aiding, salt, tdir, t_acc):
            r, v = pos.linear(), vel.linear()
            P = P_flat.reshape(9, 9)

            # IMU: specific force in the world frame (attitude taken as known)
            drag = -p.drag_k * (v - jnp.dot(v, tdir) * tdir)
            f_true = tdir * t_acc[0] + drag
            f_meas = f_true + bias + _noise(key, k, salt[0] + 1, (3,), p.accel_noise)

            # predict
            a = f_meas - x[6:] - G * ez
            x = x.at[:3].add(x[3:6] * DT + 0.5 * a * DT * DT)
            x = x.at[3:6].add(a * DT)
            F = jnp.eye(9)
            F = F.at[:3, 3:6].set(jnp.eye(3) * DT)
            F = F.at[:3, 6:].set(-0.5 * jnp.eye(3) * DT * DT)
            F = F.at[3:6, 6:].set(-jnp.eye(3) * DT)
            qa = p.accel_noise**2 * DT
            Qd = jnp.diag(jnp.concatenate([jnp.full(3, qa * DT * DT / 3), jnp.full(3, qa), jnp.full(3, 4e-6 * DT)]))
            P = F @ P @ F.T + Qd

            # GPS
            H = jnp.zeros((3, 9)).at[:, :3].set(jnp.eye(3))
            z = r + _noise(key, k, salt[0] + 2, (3,), p.gps_noise)
            xg, Pg = _kf_update(x, P, H, z, p.gps_noise)
            use = gps_ok & gps_tick
            x, P = jnp.where(use, xg, x), jnp.where(use, Pg, P)
            # optical flow (horizontal velocity)
            H = jnp.zeros((2, 9)).at[0, 3].set(1.0).at[1, 4].set(1.0)
            z = flow_scale * v[:2] + flow_bias + _noise(key, k, salt[0] + 3, (2,), p.flow_noise)
            xf, Pf = _kf_update(x, P, H, z, p.flow_noise)
            use = aid_tick & (aiding[0] > 0.5)
            x, P = jnp.where(use, xf, x), jnp.where(use, Pf, P)
            # baro
            H = jnp.zeros((1, 9)).at[0, 2].set(1.0)
            z = r[2:3] + _noise(key, k, salt[0] + 4, (1,), p.baro_noise)
            xb, Pb = _kf_update(x, P, H, z, p.baro_noise)
            use = aid_tick & (aiding[1] > 0.5)
            x, P = jnp.where(use, xb, x), jnp.where(use, Pb, P)

            # position controller on the estimate, following the real route
            a_cmd = p.kp * (p_ref - x[:3]) + p.kd * (v_ref - x[3:6]) + a_ref
            v_est = x[3:6]
            thrust = a_cmd + G * ez + p.drag_k * (v_est - v_est[2] * ez)
            thrust = thrust.at[2].set(jnp.maximum(thrust[2], 0.3 * G))
            horiz = jnp.linalg.norm(thrust[:2])
            limit = thrust[2] * tan_tilt
            thrust = thrust.at[:2].multiply(jnp.minimum(1.0, limit / jnp.maximum(horiz, 1e-6)))
            mag = jnp.minimum(jnp.linalg.norm(thrust), t_max)
            d_cmd = thrust / jnp.linalg.norm(thrust)
            tdir = tdir + (d_cmd - tdir) * (DT / p.attitude_tau_s)
            tdir = tdir / jnp.linalg.norm(tdir)

            pose = el.SpatialTransform(angular=el.Quaternion(_quat_up_to(tdir)), linear=r)
            still = el.SpatialMotion(linear=v, angular=jnp.zeros(3))
            return (
                pose,
                still,
                x,
                P.reshape(81),
                tdir,
                jnp.array([mag]),
                jnp.array([jnp.where(gps_ok, 1.0, 0.0)]),
                jnp.array([jnp.linalg.norm(x[:2] - r[:2])]),
                jnp.array([jnp.linalg.norm(r - p_ref)]),
                jnp.array([t]),
            )

        return q.map(
            (el.WorldPos, el.WorldVel, NavX, NavP, ThrustDir, ThrustAccel, GpsOk, NavError, PathError, SimTime),
            update,
        )

    @el.map
    def forces(f: el.Force, vel: el.WorldVel, tdir: ThrustDir, t_acc: ThrustAccel, inertia: el.Inertia) -> el.Force:
        m = inertia.mass()
        v = vel.linear()
        drag = -p.drag_k * (v - jnp.dot(v, tdir) * tdir)
        return f + el.SpatialForce(linear=m * (tdir * t_acc[0] + drag - G * ez))

    world = el.World()
    p0, v0 = np.asarray(track.pos[0]), np.asarray(track.vel[0])
    P0 = np.diag([2.0] * 3 + [0.5] * 3 + [0.1**2] * 3).reshape(81)

    def drone(name: str, use_flow: float, salt: float):
        x0 = np.concatenate([p0, v0, np.zeros(3)])
        world.spawn(
            [
                el.Body(
                    world_pos=el.SpatialTransform(linear=jnp.asarray(p0)),
                    world_vel=el.SpatialMotion(linear=jnp.asarray(v0)),
                    inertia=el.SpatialInertia(p.mass_kg, jnp.array([0.02, 0.02, 0.04])),
                ),
                el.C(NavX, jnp.asarray(x0)),
                el.C(NavP, jnp.asarray(P0)),
                el.C(Aiding, jnp.array([use_flow, 1.0])),
                el.C(Salt, jnp.array([salt])),
                el.C(ThrustDir, jnp.array([0.0, 0.0, 1.0])),
                el.C(ThrustAccel, jnp.array([G])),
                el.C(GpsOk, jnp.array([1.0])),
                el.C(NavError, jnp.array([0.0])),
                el.C(PathError, jnp.array([0.0])),
                el.C(SimTime, jnp.array([0.0])),
            ],
            name=name,
        )

    # Same noise salt: both drones see identical sensor noise; only the aiding differs.
    drone("kestrel", 1.0, 10.0)
    drone("imu_only", 0.0, 10.0)
    world.spawn(
        [
            el.Body(world_pos=el.SpatialTransform(linear=jnp.asarray(p0))),
            el.C(GhostMarker, jnp.array([1.0])),
        ],
        name="real",
    )
    if center is not None:
        # A fixed marker the editor camera can hang off; it never moves.
        world.spawn([el.Body(world_pos=el.SpatialTransform(linear=jnp.asarray(np.asarray(center, dtype=float))))], name="center")
    system = ghost | flight_software | el.six_dof(sys=forces)
    return world, system
