"""Editor layout: chase view of the three drones plus the numbers that matter."""

from elodin import ui

BLUE = ui.color(70, 140, 255)
ORANGE = ui.color(255, 150, 40)
GREEN = ui.color(80, 220, 110, 150)


def build() -> ui.Schematic:
    return ui.schematic(
        ui.hsplit(
            ui.viewport(
                name="Chase",
                fov=50.0,
                active=True,
                show_grid=True,
                show_arrows=False,
                pos="kestrel.world_pos.translate_world(-45, -45, 30)",
                look_at="kestrel.world_pos",
                up="(0, 0, 1)",
                smoothing=0.85,
                share=0.68,
            ),
            ui.vsplit(
                ui.graph(
                    "kestrel.path_error[0], imu_only.path_error[0]",
                    name="Distance from the real flight (m)",
                    colors=["blue", "orange"],
                ),
                ui.graph(
                    "kestrel.nav_error[0], imu_only.nav_error[0]",
                    name="Navigation error (m)",
                    colors=["blue", "orange"],
                ),
                ui.graph("kestrel.gps_ok[0]", name="GPS available", colors=["green"]),
                share=0.32,
            ),
        ),
        ui.object_3d("real.world_pos", mesh=ui.sphere(radius=1.6, color=GREEN)),
        ui.object_3d("kestrel.world_pos", mesh=ui.box(x=1.6, y=1.6, z=0.35, color=BLUE)),
        ui.object_3d("imu_only.world_pos", mesh=ui.box(x=1.6, y=1.6, z=0.35, color=ORANGE)),
        ui.line_3d("real.world_pos", line_width=2.0, color=ui.color(80, 220, 110, 160), perspective=False),
        ui.line_3d("kestrel.world_pos", line_width=2.5, color=BLUE, perspective=False),
        ui.line_3d("imu_only.world_pos", line_width=2.5, color=ORANGE, perspective=False),
    )
