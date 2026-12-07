"""Kestrel on Elodin's drone stack.

The airframe, motors and inner loops are Elodin's drone example (vendored in
`elodin_drone/`): the EDU-450 with its measured thrust curve, motor RPM lag,
attitude and rate controllers, and its IMU and MEKF models, all at 900 Hz.
Kestrel replaces the example's scripted attitude plan with navigation and
guidance:

  * the MEKF runs in the loop, and navigation rotates the simulated IMU's
    specific force with the MEKF's attitude estimate, not the true attitude;
  * a position/velocity/accel-bias Kalman filter fuses GPS when it has it and
    falls back to optical flow + baro when GPS is jammed;
  * a position controller follows a real recorded PX4 route and hands roll,
    pitch, yaw rate and collective throttle to Elodin's attitude controller.

Two drones fly the same route with the same noise: `kestrel` (flow + baro
fallback) and `imu_only` (IMU + baro, like a typical drone without a flow
sensor). A third entity, `real`, replays the recorded flight as a ghost.

Frame: ENU world, FLU body, as in Elodin's drone example.
NOTE: no `from __future__ import annotations`; @el.map reads the annotations.
"""

import os
import sys
import typing as ty
from dataclasses import dataclass

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np

_VENDOR = os.path.join(os.path.dirname(__file__), "elodin_drone")
if _VENDOR not in sys.path:
    sys.path.insert(0, _VENDOR)

import config as dcfg  # noqa: E402
import control  # noqa: E402
import mekf  # noqa: E402
import motors  # noqa: E402
import sensors  # noqa: E402
import sim as dsim  # noqa: E402
import util as dutil  # noqa: E402

from .replay import Track  # noqa: E402

G = 9.81
RATE_HZ = 300.0
DT = 1.0 / RATE_HZ


@dataclass(frozen=True)
class FlightParams:
    gps_noise: float = 1.5  # m
    flow_noise: float = 0.25  # m/s
    flow_scale_err: float = 0.06
    flow_bias: float = 0.08  # m/s
    baro_noise: float = 0.5  # m
    accel_noise: float = 0.35  # m/s^2, nav process noise
    kp: float = 1.0
    kd: float = 1.8
    ki: float = 0.05
    max_tilt_deg: float = 45.0
    gps_off_s: float = 25.0
    gps_on_s: float = 85.0
    seed: int = 3


def edu450(start_pos: np.ndarray, seconds: float) -> "dcfg.Config":
    """Elodin's EDU-450 configuration (examples/drone/main.py), started on the route."""
    return dcfg.Config(
        control=dcfg.Control(
            rate_pid_gains=np.array([[0.40, 0.40, 2.50], [0.02, 0.02, 0.02], [0.05, 0.05, 0.01]]),
            angle_p_gains=np.array([4.0, 4.0, 1.0]),
            motor_thrust_exponent=0.65,
            motor_thrust_hover=0.58,  # Kestrel: hover throttle at 1.87 kg from the bench thrust curve
            attitude_control_input_tc=0.1,
            pilot_yaw_rate_tc=0.1,
        ),
        # Kestrel: the example's 1 kg gives thrust/weight 3.7 on this thrust
        # curve; 1.87 kg gives 2.0, the median measured on the real PX4 logs.
        mass=1.87,
        inertia_diagonal=np.array([0.1, 0.1, 0.2]),
        start_pos=np.asarray(start_pos, dtype=float),
        start_euler_angles=np.array([0.0, 0.0, 0.0]),
        motor_positions=dutil.motor_positions(np.pi * np.array([0.25, -0.75, 0.75, -0.25]), 0.24),
        motor_thrust_directions=np.array([[0.0, 0.0, 1.0]] * 4),
        motor_thrust_curve_path="./motor_thrust_curve.csv",
        simulation_rate=RATE_HZ,
        frame=dcfg.Frame.QUAD_X,
        fast_loop_time_step=1.0 / 900.0,
        simulation_time=seconds,
        sensor_noise=True,
    )


ROTOR_DRAG_K = 0.30  # 1/s, median rotor drag fitted across the PX4 logs (scripts/fit_models.py)


@el.map
def fitted_drag(vel: el.WorldVel, pos: el.WorldPos) -> dsim.BodyDrag:
    """Rotor drag fitted from real flights, in place of the example's v|v| hover-test drag.

    In-plane velocity is opposed linearly (a_xy = -k v_xy in the rotor plane),
    which is what the PX4 logs show; it is returned in the world frame, as the
    example's apply_body_forces expects.
    """
    v = vel.linear()
    z = pos.angular() @ jnp.array([0.0, 0.0, 1.0])
    return -dcfg.Config.GLOBAL.mass * ROTOR_DRAG_K * (v - jnp.dot(v, z) * z)


@el.map
def ground(pos: el.WorldPos, vel: el.WorldVel, _m: motors.MotorRpm) -> tuple[el.WorldPos, el.WorldVel]:
    """Flat ground at z = 0: a drone that reaches it stops there (a crash)."""
    r, v = pos.linear(), vel.linear()
    hit = r[2] < 0.0
    return (
        el.SpatialTransform(angular=pos.angular(), linear=jnp.where(hit, r.at[2].set(0.0), r)),
        el.SpatialMotion(linear=jnp.where(hit, jnp.zeros(3), v), angular=jnp.where(hit, jnp.zeros(3), vel.angular())),
    )


def vec(name: str, n: int) -> ty.Any:
    return ty.Annotated[jax.Array, el.Component(name, el.ComponentType(el.PrimitiveType.F64, (n,)))]


NavX = vec("nav_x", 9)
NavP = vec("nav_p", 81)
PosInt = vec("pos_int", 3)
Aiding = vec("aiding", 2)  # [use_flow, use_baro]
Salt = vec("salt", 1)
GpsOk = vec("gps_ok", 1)
NavError = vec("nav_error", 1)
PathError = vec("path_error", 1)
SimTime = vec("sim_time", 1)
# Latched in-sim for Monte Carlo: [worst path error while GPS is jammed,
# worst nav error while jammed, lowest altitude reached].
OutageMax = vec("outage_max", 3)
GhostMarker = vec("ghost_marker", 1)
Center = vec("center_marker", 1)


def _noise(key, tick, salt, shape, sigma):
    k = jax.random.fold_in(jax.random.fold_in(key, tick), salt.astype(jnp.int32))
    return sigma * jax.random.normal(k, shape)


def _kf_update(x, P, H, z, r):
    # One row at a time: same as the batch update for independent noise, no inverse.
    for i in range(H.shape[0]):
        h = H[i]
        s = h @ P @ h + r * r
        k = P @ h / s
        x = x + k * (z[i] - h @ x)
        P = P - jnp.outer(k, h @ P)
    return x, P


def build(track: Track, p: FlightParams = FlightParams(), seconds: float = 120.0, center=None):
    cfg = edu450(track.pos[0], seconds)
    cfg.set_as_global()

    ref_pos = jnp.asarray(track.pos)
    ref_vel = jnp.asarray(track.vel)
    ref_acc = jnp.asarray(np.gradient(track.vel, track.dt, axis=0))
    ref_q = jnp.asarray(track.q)
    n_ref = len(track.pos)
    key = jax.random.PRNGKey(p.seed)
    rng = np.random.default_rng(p.seed)
    flow_scale = 1.0 + float(rng.uniform(-p.flow_scale_err, p.flow_scale_err))
    flow_bias = jnp.asarray(rng.uniform(-p.flow_bias, p.flow_bias, 2))
    # Collective throttle for a requested total thrust, from the example's own
    # bench thrust curve and its throttle -> PWM mapping (not linear).
    import params as dparams

    curve = np.genfromtxt(os.path.join(_VENDOR, "motor_thrust_curve.csv"), delimiter=",", skip_header=1)
    a_exp = cfg.control.motor_thrust_exponent
    us = np.linspace(0.02, 1.0, 200)
    lin = (-(1 - a_exp) + np.sqrt((1 - a_exp) ** 2 + 4 * a_exp * us)) / (2 * a_exp)
    pwm = lin * (dparams.MOT_PWM_THST_MAX - dparams.MOT_PWM_THST_MIN) + dparams.MOT_PWM_THST_MIN
    total = 4.0 * np.interp(pwm, curve[:, 0], curve[:, 1])
    thrust_table, throttle_table = jnp.asarray(total), jnp.asarray(us)
    tan_tilt = float(np.tan(np.radians(p.max_tilt_deg)))
    ez = jnp.array([0.0, 0.0, 1.0])

    def ref_at(tick):
        i = jnp.clip((tick * DT / track.dt).astype(jnp.int32), 0, n_ref - 1)
        return ref_pos[i], ref_vel[i], ref_acc[i], ref_q[i]

    @el.system
    def ghost(
        tick: el.Query[el.SimulationTick],
        q: el.Query[GhostMarker, el.WorldPos],
    ) -> el.Query[el.WorldPos]:
        pos, _, _, quat = ref_at(tick[0])
        return q.map(el.WorldPos, lambda _m, _p: el.SpatialTransform(angular=el.Quaternion(quat), linear=pos))

    @el.system
    def guidance(
        tick: el.Query[el.SimulationTick],
        q: el.Query[el.WorldPos, el.WorldVel, sensors.Accel, mekf.AttEst, NavX, NavP, PosInt, Aiding, Salt, OutageMax],
    ) -> el.Query[
        control.AngleDesired, control.ThrottleCmd, NavX, NavP, PosInt, GpsOk, NavError, PathError, SimTime, OutageMax
    ]:
        k = tick[0]
        t = k * DT
        p_ref, v_ref, a_ref, _ = ref_at(k)
        gps_ok = (t < p.gps_off_s) | (t >= p.gps_on_s)
        gps_tick = (k % 60) == 0  # 5 Hz
        aid_tick = (k % 30) == 0  # 10 Hz

        def update(pos, vel, accel, att_est, x, P_flat, pint, aiding, salt, omax):
            r, v = pos.linear(), vel.linear()
            P = P_flat.reshape(9, 9)

            # predict with the simulated IMU, rotated by the MEKF's estimate
            f_world = G * (att_est @ accel)  # the example's accel is in g
            a = f_world - x[6:] - G * ez
            x = x.at[:3].add(x[3:6] * DT + 0.5 * a * DT * DT)
            x = x.at[3:6].add(a * DT)
            F = jnp.eye(9)
            F = F.at[:3, 3:6].set(jnp.eye(3) * DT)
            F = F.at[:3, 6:].set(-0.5 * jnp.eye(3) * DT * DT)
            F = F.at[3:6, 6:].set(-jnp.eye(3) * DT)
            qa = p.accel_noise**2 * DT
            Qd = jnp.diag(jnp.concatenate([jnp.full(3, qa * DT * DT / 3), jnp.full(3, qa), jnp.full(3, 4e-6 * DT)]))
            P = F @ P @ F.T + Qd

            H = jnp.zeros((3, 9)).at[:, :3].set(jnp.eye(3))
            xg, Pg = _kf_update(x, P, H, r + _noise(key, k, salt[0] + 2, (3,), p.gps_noise), p.gps_noise)
            use = gps_ok & gps_tick
            x, P = jnp.where(use, xg, x), jnp.where(use, Pg, P)
            H = jnp.zeros((2, 9)).at[0, 3].set(1.0).at[1, 4].set(1.0)
            z = flow_scale * v[:2] + flow_bias + _noise(key, k, salt[0] + 3, (2,), p.flow_noise)
            xf, Pf = _kf_update(x, P, H, z, p.flow_noise)
            use = aid_tick & (aiding[0] > 0.5)
            x, P = jnp.where(use, xf, x), jnp.where(use, Pf, P)
            H = jnp.zeros((1, 9)).at[0, 2].set(1.0)
            z = r[2:3] + _noise(key, k, salt[0] + 4, (1,), p.baro_noise)
            xb, Pb = _kf_update(x, P, H, z, p.baro_noise)
            use = aid_tick & (aiding[1] > 0.5)
            x, P = jnp.where(use, xb, x), jnp.where(use, Pb, P)

            # follow the recorded route on the estimate
            err = p_ref - x[:3]
            v_est = x[3:6]
            # horizontal: PD on position plus the route's own acceleration
            pint = pint.at[:2].set(jnp.clip(0.999 * pint[:2] + err[:2] * DT, -5.0, 5.0))  # leaky, no windup
            a_xy = p.kp * err[:2] + p.kd * (v_ref[:2] - v_est[:2]) + p.ki * pint[:2] + a_ref[:2]
            # vertical: altitude -> climb rate -> thrust, with an integrator
            # that learns the real hover throttle (cascaded, as in PX4)
            vz_cmd = jnp.clip(1.2 * err[2] + v_ref[2], -4.0, 4.0)
            vz_err = vz_cmd - v_est[2]
            pint = pint.at[2].set(jnp.clip(pint[2] + 0.04 * vz_err * DT, -0.25, 0.25))
            a_z = 2.5 * vz_err
            thrust = jnp.concatenate([a_xy + ROTOR_DRAG_K * v_est[:2], jnp.array([G + a_z])])
            thrust = thrust.at[2].set(jnp.maximum(thrust[2], 0.3 * G))
            horiz = jnp.linalg.norm(thrust[:2])
            thrust = thrust.at[:2].multiply(jnp.minimum(1.0, thrust[2] * tan_tilt / jnp.maximum(horiz, 1e-6)))
            # Thrust budget: keep 15 % of the motors for attitude control. Past
            # it, give up horizontal acceleration before vertical, so the mixer
            # never saturates and the drone keeps attitude authority.
            a_max = 0.85 * thrust_table[-1] / cfg.mass
            thrust = thrust.at[2].set(jnp.minimum(thrust[2], a_max))
            h_room = jnp.sqrt(jnp.maximum(a_max**2 - thrust[2] ** 2, 0.0))
            horiz = jnp.linalg.norm(thrust[:2])
            thrust = thrust.at[:2].multiply(jnp.minimum(1.0, h_room / jnp.maximum(horiz, 1e-6)))
            mag = jnp.linalg.norm(thrust)
            d = thrust / mag

            # thrust direction -> roll, pitch in the current yaw frame
            roll_e, pitch_e, yaw_e = dutil.quat_to_euler(att_est)
            cy, sy = jnp.cos(yaw_e), jnp.sin(yaw_e)
            dx, dy = cy * d[0] + sy * d[1], -sy * d[0] + cy * d[1]
            roll = jnp.arcsin(jnp.clip(-dy, -1.0, 1.0))
            pitch = jnp.arctan2(dx, d[2])
            # yaw rate 0, as the example flies; the estimated yaw only orients the tilt
            angle = jnp.array([roll, pitch, 0.0])
            throttle = jnp.array([jnp.interp(cfg.mass * mag, thrust_table, throttle_table) + pint[2]])

            nav_err = jnp.linalg.norm(x[:2] - r[:2])
            path_err = jnp.linalg.norm(r - p_ref)
            jammed = ~gps_ok
            omax_new = jnp.array(
                [
                    jnp.where(jammed, jnp.maximum(omax[0], path_err), omax[0]),
                    jnp.where(jammed, jnp.maximum(omax[1], nav_err), omax[1]),
                    jnp.minimum(omax[2], r[2]),
                ]
            )
            return (
                angle,
                throttle,
                x,
                P.reshape(81),
                pint,
                jnp.array([jnp.where(gps_ok, 1.0, 0.0)]),
                jnp.array([nav_err]),
                jnp.array([path_err]),
                jnp.array([t]),
                omax_new,
            )

        return q.map(
            (control.AngleDesired, control.ThrottleCmd, NavX, NavP, PosInt, GpsOk, NavError, PathError, SimTime, OutageMax),
            update,
        )

    world = el.World()
    p0, v0 = np.asarray(track.pos[0]), np.asarray(track.vel[0])
    P0 = np.diag([2.0] * 3 + [0.5] * 3 + [0.1**2] * 3).reshape(81)

    def drone(name: str, use_flow: float, salt: float):
        world.spawn(
            [
                el.Body(
                    world_pos=cfg.spatial_transform,
                    world_vel=el.SpatialMotion(linear=jnp.asarray(v0)),
                    inertia=cfg.spatial_inertia,
                ),
                dsim.Drone(),
                motors.Motors(),
                sensors.IMU(),
                control.AttitudeController(),
                mekf.MEKF(),
                el.C(NavX, jnp.asarray(np.concatenate([p0, v0, np.zeros(3)]))),
                el.C(NavP, jnp.asarray(P0)),
                el.C(PosInt, jnp.zeros(3)),
                el.C(Aiding, jnp.array([use_flow, 1.0])),
                el.C(Salt, jnp.array([salt])),
                el.C(GpsOk, jnp.array([1.0])),
                el.C(NavError, jnp.array([0.0])),
                el.C(PathError, jnp.array([0.0])),
                el.C(SimTime, jnp.array([0.0])),
                el.C(OutageMax, jnp.array([0.0, 0.0, 1.0e9])),
            ],
            name=name,
        )

    drone("kestrel", 1.0, 10.0)
    drone("imu_only", 0.0, 10.0)
    # The ghost and the camera marker are kinematic (no el.Body), so the drone
    # example's gravity and drag never act on them.
    world.spawn([el.C(el.WorldPos, el.SpatialTransform(linear=jnp.asarray(p0))), el.C(GhostMarker, jnp.array([1.0]))], name="real")
    if center is not None:
        c = jnp.asarray(np.asarray(center, float))
        world.spawn([el.C(el.WorldPos, el.SpatialTransform(linear=c)), el.C(Center, jnp.array([1.0]))], name="center")

    non_effectors = (
        ghost
        | mekf.update_filter
        | guidance
        | control.update_target_attitude
        | control.attitude_control
        | control.rate_pid_state
        | control.rate_control
        | motors.output
    )
    effectors = (
        dsim.gravity
        | fitted_drag
        | dsim.motor_thrust_response
        | motors.update_rotation  # spins the EDU-450 propellers from simulated RPM
        | dsim.body_thrust
        | dsim.apply_body_forces
    )
    inner = dsim.inner_loop(
        round(cfg.dt / cfg.fast_loop_time_step),
        el.six_dof(cfg.fast_loop_time_step, effectors, integrator=el.Integrator.SemiImplicit) | ground | sensors.imu,
    )
    return world, non_effectors | inner
