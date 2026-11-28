import numpy as np

from kestrel.nav import G, NavConfig, NavFilter

DT = 0.02


def circle(t):
    """Level circle, radius 40 m at 8 m/s, in NED."""
    w = 8.0 / 40.0
    p = np.array([40 * np.cos(w * t), 40 * np.sin(w * t), -30.0])
    v = np.array([-8 * np.sin(w * t), 8 * np.cos(w * t), 0.0])
    a = np.array([-40 * w * w * np.cos(w * t), -40 * w * w * np.sin(w * t), 0.0])
    return p, v, a


def fly(cfg, gps_until, seconds=90.0, bias=(0.06, -0.05, 0.03), seed=0):
    rng = np.random.default_rng(seed)
    p0, v0, _ = circle(0.0)
    nf = NavFilter(cfg, p0 + rng.normal(0, 1.0, 3), v0)
    R = np.eye(3)
    err = []
    for i in range(1, int(seconds / DT)):
        t = i * DT
        p, v, a = circle(t)
        f = a - np.array([0.0, 0.0, G]) + np.array(bias) + rng.normal(0, 0.3, 3)
        nf.predict(f, R, DT)
        if t < gps_until and i % 10 == 0:
            nf.gps(p + rng.normal(0, 1.5, 3))
        if i % 5 == 0:
            nf.flow(v[:2] + rng.normal(0, 0.25, 2))
            nf.baro(p[2] + rng.normal(0, 0.5))
        err.append(np.linalg.norm(nf.pos[:2] - p[:2]))
    return np.array(err)


def test_converges_with_gps():
    err = fly(NavConfig(), gps_until=1e9)
    assert err[-500:].max() < 3.0


def test_learns_accel_bias_while_gps_is_up():
    rng = np.random.default_rng(1)
    nf = NavFilter(NavConfig(use_flow=False), np.zeros(3), np.zeros(3))
    bias = np.array([0.1, -0.08, 0.05])
    for i in range(1, 6000):
        nf.predict(bias - np.array([0.0, 0.0, G]) + rng.normal(0, 0.3, 3), np.eye(3), DT)
        if i % 10 == 0:
            nf.gps(rng.normal(0, 1.5, 3))
    assert np.allclose(nf.x[6:], bias, atol=0.03)


def test_flow_bounds_drift_without_gps():
    with_flow = fly(NavConfig(), gps_until=30.0)
    without = fly(NavConfig(use_flow=False), gps_until=30.0)
    assert with_flow[-1] < 10.0
    assert without[-1] > 3 * with_flow[-1]
