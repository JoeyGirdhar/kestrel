"""Editor layout: an overhead view of the route plus the numbers that matter.

Drones are drawn larger than life (scaled to the route) so they read from above.
"""

from elodin import ui

BLUE = ui.color(70, 140, 255)
ORANGE = ui.color(255, 150, 40)
GREEN = ui.color(80, 220, 110, 150)
CLEAR = ui.color(0, 0, 0, 0)


def build(span: float = 300.0) -> ui.Schematic:
    # Overhead, tilted toward the south so the whole route stays in view. The
    # camera hangs off a fixed marker at the route's center (see sim.build).
    cam = f"center.world_pos.translate_world(0, {-0.32 * span:.1f}, {0.38 * span:.1f})"
    target = "center.world_pos"
    return ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="Route",
                fov=50.0,
                active=True,
                show_grid=True,
                show_arrows=False,
                pos=cam,
                look_at=target,
                up="(0, 0, 1)",
                share=0.68,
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
                share=0.32,
            ),
        ),
        ui.object_3d("real.world_pos", mesh=ui.sphere(radius=0.022 * span, color=GREEN)),
        ui.object_3d("kestrel.world_pos", mesh=ui.box(x=0.03 * span, y=0.03 * span, z=0.006 * span, color=BLUE)),
        ui.object_3d("imu_only.world_pos", mesh=ui.box(x=0.03 * span, y=0.03 * span, z=0.006 * span, color=ORANGE)),
        ui.line_3d("real.world_pos", line_width=2.0, color=ui.color(80, 220, 110, 160), perspective=False, future_color=CLEAR),
        ui.line_3d("kestrel.world_pos", line_width=2.5, color=BLUE, perspective=False, future_color=CLEAR),
        ui.line_3d("imu_only.world_pos", line_width=2.5, color=ORANGE, perspective=False, future_color=CLEAR),
    )
