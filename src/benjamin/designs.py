"""Named leg designs and the command-line arguments that select one."""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from benjamin.geometry import HexapodGeometry

DEFAULT_DESIGN_NAME = "knee-over-hip"
DESIGN_FILE_NAME = "design.json"
DESIGN_GEOMETRIES = {
    "knee-over-hip": HexapodGeometry(),
    "outboard-knee": HexapodGeometry(
        neutral_knee_angle=math.radians(10),
        thigh_length=0.03,
    ),
}


@dataclass(frozen=True)
class Design:
    """
    A named leg design and its dimensions.

    Attributes:
        geometry: The design's dimensions.
        name: The design's name, as given on the command line.
    """

    geometry: HexapodGeometry
    name: str

    def describe(self) -> str:
        """
        Describe the design and its neutral knee angle.

        Returns:
            A short phrase naming the design and its neutral knee angle.
        """
        angle = f"{math.degrees(self.geometry.neutral_knee_angle):.0f} deg"
        return f"design {self.name}, neutral knee angle {angle}"


def add_design_arguments(parser: argparse.ArgumentParser) -> None:
    """
    Add the design name and neutral knee angle arguments.

    Args:
        parser: The parser to add the arguments to.
    """
    parser.add_argument(
        "design",
        choices=sorted(DESIGN_GEOMETRIES),
        help=f"leg design (default: {DEFAULT_DESIGN_NAME})",
        nargs="?",
    )
    parser.add_argument(
        "--neutral-knee-angle",
        help="neutral knee angle in degrees; 0 puts the foot below the knee",
        type=float,
    )


def has_design_arguments(arguments: argparse.Namespace) -> bool:
    """
    Check whether any design argument was given.

    Args:
        arguments: Parsed arguments from `add_design_arguments`.

    Returns:
        Whether a design name or neutral knee angle was given.
    """
    return (
        arguments.design is not None
        or arguments.neutral_knee_angle is not None
    )


def load_design(path: Path) -> Design:
    """
    Read a design saved with a training run, including its dimensions.

    Args:
        path: The run's design file.

    Returns:
        The saved design.
    """
    contents = json.loads(path.read_text())
    return Design(
        geometry=HexapodGeometry(**contents["geometry"]),
        name=contents["name"],
    )


def parse_design_arguments(arguments: argparse.Namespace) -> Design:
    """
    Build the design selected on the command line.

    Args:
        arguments: Parsed arguments from `add_design_arguments`.

    Returns:
        The named design, with any neutral knee angle override applied.
    """
    name = arguments.design or DEFAULT_DESIGN_NAME
    geometry = DESIGN_GEOMETRIES[name]
    if arguments.neutral_knee_angle is not None:
        geometry = replace(
            geometry,
            neutral_knee_angle=math.radians(arguments.neutral_knee_angle),
        )
    return Design(geometry=geometry, name=name)


def save_design(design: Design, path: Path) -> None:
    """
    Write a design, including its dimensions, to a file.

    Args:
        design: The design to save.
        path: The file to write.
    """
    path.write_text(json.dumps(asdict(design), indent=2) + "\n")
