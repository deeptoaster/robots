"""Command-line MuJoCo viewer for Benjamin's designs and gait."""

import argparse
import time
from collections.abc import Callable

import mujoco
import mujoco.viewer

from benjamin.designs import (
    Design,
    add_design_arguments,
    parse_design_arguments,
)
from benjamin.environment import CONTROL_PERIOD, HexapodEnvironment
from benjamin.gait import GaitRunner
from benjamin.model import build_model, reset_to_neutral_pose

TRACKING_CAMERA_DISTANCE = 0.6


def main() -> None:
    """Open the viewer in the mode chosen on the command line."""
    parser = argparse.ArgumentParser(
        description="View Benjamin with servo sliders or the scripted gait."
    )
    add_design_arguments(parser)
    parser.add_argument(
        "--gait",
        action="store_true",
        help="walk the scripted gait and print how far each motion went",
    )
    arguments = parser.parse_args()

    if arguments.gait:
        play_gait(parse_design_arguments(arguments))
    else:
        show_sliders(parse_design_arguments(arguments))


def open_tracking_viewer(
    environment: HexapodEnvironment,
    step: Callable[[], None],
) -> None:
    """
    Run `step` each control period until the viewer closes.

    Args:
        environment: The environment to show.
        step: Advances the environment by one control period.
    """
    with mujoco.viewer.launch_passive(
        environment.model,
        environment.data,
    ) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = environment.torso_id
        viewer.cam.distance = TRACKING_CAMERA_DISTANCE
        while viewer.is_running():
            step_start = time.perf_counter()
            step()
            viewer.sync()
            time.sleep(
                max(0.0, CONTROL_PERIOD - (time.perf_counter() - step_start))
            )


def play_gait(design: Design) -> None:
    """
    Walk the scripted gait in the viewer.

    Args:
        design: The design to walk.
    """
    environment = HexapodEnvironment(design.geometry)
    print(f"Walking the scripted gait with {design.describe()}.")
    print("Close the viewer to stop.")
    open_tracking_viewer(environment, GaitRunner(environment).step)


def show_sliders(design: Design) -> None:
    """
    Open the interactive viewer with servo sliders.

    Args:
        design: The design to show.
    """
    model = build_model(design.geometry)
    data = mujoco.MjData(model)
    reset_to_neutral_pose(model, data)
    print(f"Showing {design.describe()}.")
    print("Drag the servo sliders in the Control panel.")
    mujoco.viewer.launch(model, data)
