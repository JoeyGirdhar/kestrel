# Kestrel

A drone that keeps flying when its GPS is jammed, built on [Elodin](https://github.com/elodin-sys/elodin)'s drone stack and grounded in real PX4 flight logs.

GPS jamming is now routine wherever small drones fly near conflict, and a drone that loses GPS usually drifts off or flies away. Kestrel flies real recorded routes, loses GPS partway through, and falls back to its IMU, a downward optical flow sensor and its barometer to stay on course.

![Kestrel in the Elodin editor](docs/kestrel_run.gif)

*Elodin's EDU-450 (propellers spinning from simulated motor RPM) flying a real PX4 route. Green is the real recorded flight, blue is Kestrel, orange is the same drone on IMU + baro only. GPS is jammed from 25 s to 85 s. Top and chase views, 4x replay.*

## How long can GPS be jammed?

Answered with `elodin monte-carlo` (`campaign/`): 120 Latin-hypercube runs over 12 real routes, jamming for 10 to 150 s at a random time, each scored on the worst distance from where the real drone flew while jammed. Metrics are latched inside the sim and every run is counted.

![Margin campaign](out/margin.png)

| GPS jammed for | Kestrel within 10 m | IMU + baro within 10 m |
|---|---|---|
| 10-40 s | 26/26 | 0/26 |
| 40-70 s | 24/25 | 0/25 |
| 70-100 s | 22/26 | 0/26 |
| 100-130 s | 18/26 | 0/26 |
| 130-150 s | 9/17 | 0/17 |

Median worst drift is **6.0 m for Kestrel** and **1.4 km for IMU + baro**; the worst Kestrel run in 120 is 20 m.

A separate 59-run certification on a fresh seed (`campaign/spec_cert.toml`) asked whether Kestrel stays within 10 m in at least 95 % of 10 to 40 s jamming events. It does not certify: 57/59 passed, which is 88.3 to 99.6 % at 95 % confidence (Clopper-Pearson). The two misses were 13.1 m and 15.3 m, both on 35-38 s jams, and every run stayed within 16 m.

## What to keep in mind

* **The IMU + baro baseline in the sim is inflated by the attitude estimate.** The drone example's MEKF is off by a median 4 to 8 degrees of tilt while the drone maneuvers, even with GPS (`scripts/mekf_tilt_check.py`; it treats the accelerometer as a gravity reference, which only holds in steady flight). Without GPS, a drone on IMU + baro turns that tilt error straight into drift, so the 1.4 km median above is mostly the MEKF. On real recorded IMU data with PX4's own attitude, the same IMU + baro drift is about 94 m after 60 s (table below). Kestrel holds in both: about 8 m on real IMU data and about 6 m in the sim, because flow corrects velocity directly.
* **Optical flow is synthesized** from the true velocity with a small flow sensor's errors, since none of the logs have a flow sensor.
* **Jamming is modeled as GPS simply disappearing.** No spoofing, multipath or partial degradation.
* **Attitude control flies on the true attitude**, as in Elodin's example; only navigation uses the MEKF.
* **Envelope.** 12 routes up to 12 m/s; the 450-class drone at thrust/weight 2 can't track the faster racing-style logs even with GPS.

## Flying on Elodin's drone stack

`kestrel/elodin_drone/` is Elodin's drone example (EDU-450 thrust curve, motor RPM model, attitude and rate controllers, IMU and MEKF, 900 Hz inner loop), vendored under Apache-2.0. `kestrel/flight.py` replaces the example's scripted attitude plan with navigation and guidance:

* **The MEKF runs in the loop.** Navigation rotates the simulated IMU's specific force with the MEKF's attitude estimate, not the simulator's true attitude.
* **GPS fallback.** A position / velocity / accel-bias Kalman filter fuses GPS when it has it and falls back to optical flow and baro when it is jammed.
* **Route following.** A position controller follows the recorded route and hands roll, pitch, yaw rate and collective throttle to Elodin's attitude controller. Throttle comes from the example's own bench thrust curve, and a thrust budget keeps 15 % of the motors for attitude control.

Grounded in the logs rather than the example's defaults:

* **Rotor drag** uses the 0.30 1/s fitted from real flights in place of the example's quadratic hover-test drag.
* **Mass** is 1.87 kg so thrust/weight is 2.0, the median measured on the logs (the example's 1 kg gives 3.7 on this thrust curve).
* **Routes** are the 12 real flights that stay inside the EDU-450's envelope at that weight (up to 12 m/s). Faster racing-style logs are left out rather than flown badly.

## Grounded in real flights

Everything comes from 36 public quadrotor logs from [PX4 Flight Review](https://review.px4.io) (CC BY).

* **Drone model.** Rotor drag, IMU noise and thrust headroom are fitted from the logs (`scripts/fit_models.py`). Rotor drag comes out at 0.23 to 0.35 1/s across ten different airframes once the accelerometer is averaged over half a second.
* **Navigation on real sensor data.** The navigation filter (`kestrel/nav.py`) is run on each flight's real recorded IMU, attitude and barometer, with GPS cut for 60 s, and compared against where the drone actually was (`scripts/gps_outage_replay.py`):

| | 10 s | 30 s | 60 s |
|---|---|---|---|
| IMU only | 6.5 m | 32.5 m | 93.9 m |
| IMU + baro | 5.6 m | 31.7 m | 98.8 m |
| **Kestrel (IMU + baro + flow)** | **1.9 m** | **4.4 m** | **7.9 m** |

![GPS outage replay](out/gps_outage.png)

The logs have no optical flow sensor, so flow is synthesized from each flight's logged velocity with the errors a small flow sensor really has (0.25 m/s noise, up to 8 % scale error, up to 0.1 m/s bias). IMU, attitude and barometer are the real recorded samples.

An earlier point-mass version of the sim (`kestrel/sim.py`, `scripts/campaign.py`) is kept for comparison: over 24 routes it held a 6.2 m median against 77 m for IMU + baro (`out/campaign.png`).

## Running it

Needs Python 3.13, Elodin 0.22 and the dependencies in `pyproject.toml`, PX4 logs in `../kestrel-data/px4`, and the EDU-450 model from the Elodin repo (`assets/edu-450-v2-drone.glb`, Apache-2.0) in `assets/`.

```bash
python -m pytest
python scripts/flight_headless.py <log.ulg>
ELODIN_ASSETS=assets python scripts/flight_serve.py <log.ulg> run 0.0.0.0:2240   # then: elodin editor 127.0.0.1:2240
elodin monte-carlo run campaign/main.py --campaign campaign/campaign.toml --spec campaign/spec.toml --out out/mc
python scripts/gps_outage_replay.py ../kestrel-data/px4 out && python scripts/plot_outage.py out
```
