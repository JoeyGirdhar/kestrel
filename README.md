# Kestrel

A drone that keeps flying when its GPS dies, simulated on [Elodin](https://github.com/elodin-sys/elodin) and grounded in real PX4 flight logs.

Losing GPS is one of the most common ways small drones crash or fly away. Kestrel flies real recorded routes, loses GPS partway through, and falls back to its IMU, a downward optical flow sensor and its barometer to stay on course.

![Kestrel in the Elodin editor](docs/kestrel_run.gif)

*A real 24 m/s PX4 flight (green ghost) flown by Kestrel (blue trail) and the same drone on IMU + baro only (orange trail), with GPS cut from 25 s to 85 s. Top and chase views, played back at 4x.*

## Grounded in real flights

Everything here comes from 36 public quadrotor logs from [PX4 Flight Review](https://review.px4.io) (CC BY):

* **Drone model.** Rotor drag, IMU noise and thrust headroom are fitted from the logs (`scripts/fit_models.py`). Rotor drag comes out at 0.23 to 0.35 1/s across ten different airframes once the accelerometer is averaged over half a second.
* **Navigation under GPS loss.** The navigation filter (`kestrel/nav.py`) is run on each flight's real recorded IMU, attitude and barometer, with GPS cut for 60 s partway through, and compared against where the drone actually was (`scripts/gps_outage_replay.py`).
* **The sim.** The Elodin world (`kestrel/sim.py`) flies the same routes with the fitted constants, and replays the real flight next to it as a ghost.

## Results

Horizontal position error after losing GPS, median over 35 real flights:

| | 10 s | 30 s | 60 s |
|---|---|---|---|
| IMU only | 6.5 m | 32.5 m | 93.9 m |
| IMU + baro | 5.6 m | 31.7 m | 98.8 m |
| **Kestrel (IMU + baro + flow)** | **1.9 m** | **4.4 m** | **7.9 m** |

![GPS outage replay](out/gps_outage.png)

The logs have no optical flow sensor, so flow is synthesized from each flight's logged velocity with the errors a small flow sensor really has (0.25 m/s noise, up to 8 % scale error, up to 0.1 m/s bias). IMU, attitude and barometer are the real recorded samples.

In the Elodin sim on the route above, a 60 s outage leaves Kestrel within 5.7 m of where the real drone flew, while the same drone on IMU + baro drifts 180 m away before GPS comes back.

### Campaign: 24 real routes in the Elodin sim

Each run flies a different real PX4 route and cuts GPS for 60 s at a random time (`scripts/campaign.py`). Worst distance from where the real drone actually flew, during the outage:

| | median | worst | within 10 m |
|---|---|---|---|
| **Kestrel** | **6.2 m** | **12.8 m** | **20 / 24** |
| IMU + baro | 76.7 m | 167.6 m | 0 / 24 |

![Campaign](out/campaign.png)

On one route (5405b887) the IMU + baro drone happened to end up slightly closer (10.6 m vs 12.6 m); the rest are in `out/campaign.json`.

## Running it

Needs Python 3.13 and the dependencies in `pyproject.toml`, plus PX4 logs in `../kestrel-data/px4`. The editor scene uses Elodin's EDU-450 drone model (Apache-2.0): put `assets/edu-450-v2-drone.glb` from the Elodin repo in `assets/` and set `ELODIN_ASSETS` to that folder.

```bash
python scripts/fit_models.py ../kestrel-data/px4 out
python scripts/gps_outage_replay.py ../kestrel-data/px4 out && python scripts/plot_outage.py out
python scripts/headless_run.py <log.ulg>
python scripts/campaign.py ../kestrel-data/px4 out 24 && python scripts/plot_campaign.py out
python -m pytest
python scripts/serve.py <log.ulg> run 0.0.0.0:2240   # then: elodin editor 127.0.0.1:2240
```
