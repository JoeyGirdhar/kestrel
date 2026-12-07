"""Editor layout: the whole route from above, a chase view, and the numbers.

With `rotors=True` (Kestrel on Elodin's drone stack, kestrel/flight.py) the
propellers spin from each drone's simulated motor RPM.

The drones use Elodin's EDU-450 model (assets/edu-450-v2-drone.glb, from the
Elodin repo, Apache-2.0), drawn 4x life size, with an icon once the camera is far away.
Kestrel's trail is blue, the IMU + baro drone's orange, the real flight green.
"""

from elodin import ui

BLUE = ui.color(70, 140, 255)
ORANGE = ui.color(255, 150, 40)
GREEN = ui.color(80, 220, 110, 150)
CLEAR = ui.color(0, 0, 0, 0)
DRONE = "edu-450-v2-drone.glb"


def drone(name: str, color, rotors: bool):
    """The EDU-450, spinning its propellers from simulated RPM when the sim has motors."""
    animate = [ui.joint(f"Rotor_{i + 1}", f"(0, {name}.motor_rotation[{i}], 0)") for i in range(4)] if rotors else None
    return ui.object_3d(
        f"{name}.world_pos",
        mesh=ui.glb(DRONE, scale=4.0),
        animate=animate,
        icon=ui.icon(builtin="flight", color=color, visibility=ui.visibility_range(min=150.0)),
    )


def build(span: float = 300.0, rotors: bool = False) -> ui.Schematic:
    # Overhead, tilted toward the south so the whole route stays in view. The
    # camera hangs off a fixed marker at the route's center (see sim.build).
    top = f"center.world_pos.translate_world(0, {-0.32 * span:.1f}, {0.38 * span:.1f})"
    return ui.schematic(
        ui.hsplit(
            ui.vsplit(
                ui.viewport(
                    name="Top",
                    fov=50.0,
                    active=True,
                    show_grid=True,
                    show_arrows=False,
                    pos=top,
                    look_at="center.world_pos",
                    up="(0, 0, 1)",
                    share=0.55,
                ),
                ui.viewport(
                    name="Chase",
                    fov=55.0,
                    show_grid=True,
                    show_arrows=False,
                    pos="kestrel.world_pos.translate_world(-7, -9, 3.5)",
                    look_at="kestrel.world_pos",
                    up="(0, 0, 1)",
                    smoothing=0.8,
                    share=0.45,
                ),
                share=0.7,
            ),
            ui.vsplit(
                ui.graph(
                    "imu_only.path_error[0], kestrel.path_error[0]",
                    name="Distance from the real flight (m)",
                    colors=["orange", "blue"],
                ),
                ui.graph(
                    "imu_only.nav_error[0], kestrel.nav_error[0]",
                    name="Navigation error (m)",
                    colors=["orange", "blue"],
                ),
                ui.graph("kestrel.gps_ok[0]", name="GPS available", colors=["green"]),
                share=0.3,
            ),
        ),
        ui.object_3d("real.world_pos", mesh=ui.sphere(radius=0.6, color=GREEN)),
        drone("kestrel", ui.color(70, 140, 255), rotors),
        drone("imu_only", ui.color(255, 150, 40), rotors),
        ui.line_3d("real.world_pos", line_width=2.0, color=ui.color(80, 220, 110, 160), perspective=False, future_color=CLEAR),
        ui.line_3d("kestrel.world_pos", line_width=3.0, color=BLUE, perspective=False, future_color=CLEAR),
        ui.line_3d("imu_only.world_pos", line_width=3.0, color=ORANGE, perspective=False, future_color=CLEAR),
    )
