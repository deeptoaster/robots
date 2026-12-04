"""Command-line MuJoCo viewer for Benjamin's designs."""

import argparse

import mujoco
import mujoco.viewer

from benjamin.designs import (
    Design,
    add_design_arguments,
    parse_design_arguments,
)
from benjamin.model import build_model, reset_to_neutral_pose


def main() -> None:
    """Open the viewer for the design chosen on the command line."""
    parser = argparse.ArgumentParser(
        description="View Benjamin with servo sliders.",
    )
    add_design_arguments(parser)
    show_sliders(parse_design_arguments(parser.parse_args()))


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
