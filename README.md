# Kestrel

A drone that keeps flying when its GPS dies, simulated on [Elodin](https://github.com/elodin-sys/elodin) and grounded in real PX4 flight logs.

Losing GPS is one of the most common ways small drones crash or fly away. Kestrel flies real recorded mission routes, loses GPS partway through, and falls back to its IMU, a downward optical flow sensor and its barometer to finish the route or get home.

Work in progress. Everything is grounded in public PX4 flight logs: the drone model and sensor noise are fitted from them, the navigation filter is checked by replaying their real sensor data with GPS withheld, and each sim run is shown next to a ghost of the real flight it is based on.
