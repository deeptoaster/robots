"""
Kinematic slip analysis of tripod strokes with two-servo legs.

With three feet planted and two joints per leg, each leg removes one degree of
freedom from the body, so the body keeps three. The analysis asks, for a
desired planar stroke (x, y, yaw):

* how far the feet would have to slip if the body stayed level at constant
  height, and
* how much the body must bob (z) and tilt (roll and pitch) for the stroke to be
  exactly slip-free.
"""

import argparse
import math
from dataclasses import dataclass, replace

import numpy as np

from benjamin.designs import add_design_arguments, parse_design_arguments
from benjamin.geometry import (
    HIP_RANGE,
    MOTION_STROKES,
    STROKE_LENGTH,
    STROKE_YAW,
    TRIPODS,
    FloatArray,
    HexapodGeometry,
    LegMount,
    PlanarPose,
    compute_in_plane_distance,
    compute_leg_joint_angles,
    compute_neutral_foot_position,
    list_leg_mounts,
)

SpatialPose = tuple[float, float, float, float, float, float]

ANALYZED_MOTION_NAMES = ("forward", "left", "turn left")
COLUMN_HEADINGS = (
    "neutral deg",
    "max knee torque %",
    "max hip angle deg",
    "max level slip mm",
    "max slip-free bob mm",
    "max slip-free tilt deg",
)
FINITE_DIFFERENCE_STEP = 1e-7
GRAVITY = 9.81
NEUTRAL_KNEE_ANGLES = (0, 5, 10, 17, 25, 35, 45)
SAMPLE_COUNT = 21
SOLVER_ITERATION_MAX = 20
SOLVER_RESIDUAL_MAX = 1e-12


@dataclass(frozen=True)
class StrokeAnalysis:
    """
    The worst cases over a tripod stroke.

    Attributes:
        bob_max: Largest slip-free body height change.
        hip_angle_max: Largest hip angle magnitude.
        knee_torque_max: Largest knee holding torque.
        level_slip_max: Largest foot slip with a level body.
        tilt_max: Largest slip-free body roll or pitch.
    """

    bob_max: float
    hip_angle_max: float
    knee_torque_max: float
    level_slip_max: float
    tilt_max: float


def analyze_stroke(
    geometry: HexapodGeometry,
    stroke: PlanarPose,
) -> StrokeAnalysis:
    """
    Find the worst-case slip, bob, tilt, and loads over a stroke.

    Args:
        geometry: Benjamin's dimensions.
        stroke: The body's planar displacement over one stance.

    Returns:
        The stroke's worst cases over both tripods.
    """
    leg_mounts_by_name = {
        leg_mount.name: leg_mount for leg_mount in list_leg_mounts(geometry)
    }
    tripod_leg_weight = geometry.total_mass * GRAVITY / 3
    bob_max = hip_angle_max = knee_torque_max = level_slip_max = tilt_max = 0.0
    for tripod in TRIPODS:
        leg_mounts = [leg_mounts_by_name[name] for name in tripod]
        feet_in_world = [
            compute_neutral_foot_position(geometry, leg_mount)
            for leg_mount in leg_mounts
        ]
        for fraction in np.linspace(-0.5, 0.5, SAMPLE_COUNT):
            x, y, yaw = (fraction * component for component in stroke)
            level_residuals = compute_residuals(
                geometry,
                leg_mounts,
                feet_in_world,
                (x, y, 0, 0, 0, yaw),
            )
            level_slip_max = max(
                level_slip_max,
                float(np.abs(level_residuals).max()),
            )

            z, roll, pitch = solve_slip_free_body_offsets(
                geometry,
                leg_mounts,
                feet_in_world,
                (x, y, yaw),
            )
            bob_max = max(bob_max, abs(z))
            tilt_max = max(tilt_max, abs(roll), abs(pitch))

            for leg_mount, foot_in_world in zip(leg_mounts, feet_in_world):
                foot_in_body = transform_to_body(
                    foot_in_world,
                    (x, y, z, roll, pitch, yaw),
                )
                hip_angle, knee_angle = compute_leg_joint_angles(
                    geometry,
                    leg_mount,
                    foot_in_body[0],
                    foot_in_body[1],
                )
                hip_angle_max = max(hip_angle_max, abs(hip_angle))
                knee_lever = geometry.knee_to_foot_length * math.sin(
                    knee_angle
                )
                knee_torque_max = max(
                    knee_torque_max,
                    tripod_leg_weight * abs(knee_lever),
                )
    return StrokeAnalysis(
        bob_max=bob_max,
        hip_angle_max=hip_angle_max,
        knee_torque_max=knee_torque_max,
        level_slip_max=level_slip_max,
        tilt_max=tilt_max,
    )


def compute_leg_surface_distance(
    geometry: HexapodGeometry,
    leg_mount: LegMount,
    foot_in_body: FloatArray,
) -> float:
    """
    Approximate the signed distance to the leg's reachable surface.

    Args:
        geometry: Benjamin's dimensions.
        leg_mount: The leg whose surface to measure.
        foot_in_body: The foot's body-frame position.

    Returns:
        The distance; zero on the surface.
    """
    relative_z = foot_in_body[2] - geometry.acrylic_thickness / 2
    in_plane_distance = compute_in_plane_distance(
        geometry,
        leg_mount,
        foot_in_body[0],
        foot_in_body[1],
    )
    knee_distance = math.hypot(
        in_plane_distance - geometry.thigh_length,
        relative_z - geometry.knee_height,
    )
    return knee_distance - geometry.knee_to_foot_length


def compute_residuals(
    geometry: HexapodGeometry,
    leg_mounts: list[LegMount],
    feet_in_world: list[FloatArray],
    body_pose: SpatialPose,
) -> FloatArray:
    """
    Find each planted foot's distance from its reachable surface.

    Args:
        geometry: Benjamin's dimensions.
        leg_mounts: The planted legs.
        feet_in_world: Each planted foot's world position.
        body_pose: The body's world pose.

    Returns:
        One signed distance per planted foot.
    """
    return np.array(
        [
            compute_leg_surface_distance(
                geometry,
                leg_mount,
                transform_to_body(foot_in_world, body_pose),
            )
            for leg_mount, foot_in_world in zip(leg_mounts, feet_in_world)
        ]
    )


def compute_rotation(roll: float, pitch: float, yaw: float) -> FloatArray:
    """
    Build a rotation matrix from roll, pitch, and yaw.

    Args:
        roll: Rotation about x.
        pitch: Rotation about y.
        yaw: Rotation about z.

    Returns:
        The 3x3 matrix that applies roll, then pitch, then yaw.
    """
    roll_cosine, roll_sine = math.cos(roll), math.sin(roll)
    pitch_cosine, pitch_sine = math.cos(pitch), math.sin(pitch)
    yaw_cosine, yaw_sine = math.cos(yaw), math.sin(yaw)
    roll_rotation = np.array(
        [[1, 0, 0], [0, roll_cosine, -roll_sine], [0, roll_sine, roll_cosine]]
    )
    pitch_rotation = np.array(
        [
            [pitch_cosine, 0, pitch_sine],
            [0, 1, 0],
            [-pitch_sine, 0, pitch_cosine],
        ]
    )
    yaw_rotation = np.array(
        [[yaw_cosine, -yaw_sine, 0], [yaw_sine, yaw_cosine, 0], [0, 0, 1]]
    )
    return yaw_rotation @ pitch_rotation @ roll_rotation


def solve_slip_free_body_offsets(
    geometry: HexapodGeometry,
    leg_mounts: list[LegMount],
    feet_in_world: list[FloatArray],
    planar_pose: PlanarPose,
) -> tuple[float, float, float]:
    """
    Find the body (z, roll, pitch) that keeps planted feet reachable.

    Args:
        geometry: Benjamin's dimensions.
        leg_mounts: The planted legs.
        feet_in_world: Each planted foot's world position.
        planar_pose: The body's world x, y, and yaw.

    Returns:
        The body's z, roll, and pitch.
    """
    x, y, yaw = planar_pose
    offsets = np.zeros(3)

    def evaluate(candidate: FloatArray) -> FloatArray:
        """
        Find the residuals for candidate body offsets.

        Args:
            candidate: The body's z, roll, and pitch.

        Returns:
            The residuals from `compute_residuals`.
        """
        z, roll, pitch = candidate
        return compute_residuals(
            geometry,
            leg_mounts,
            feet_in_world,
            (x, y, z, roll, pitch, yaw),
        )

    for _ in range(SOLVER_ITERATION_MAX):
        residuals = evaluate(offsets)
        if np.abs(residuals).max() < SOLVER_RESIDUAL_MAX:
            break
        jacobian = np.column_stack(
            [
                (evaluate(offsets + FINITE_DIFFERENCE_STEP * unit) - residuals)
                / FINITE_DIFFERENCE_STEP
                for unit in np.eye(3)
            ]
        )
        offsets -= np.linalg.solve(jacobian, residuals)
    return float(offsets[0]), float(offsets[1]), float(offsets[2])


def transform_to_body(point: FloatArray, body_pose: SpatialPose) -> FloatArray:
    """
    Express a world point in the body frame.

    Args:
        point: The point's world position.
        body_pose: The body's world pose.

    Returns:
        The point's body-frame position.
    """
    x, y, z, roll, pitch, yaw = body_pose
    rotation = compute_rotation(roll, pitch, yaw)
    return rotation.T @ (point - np.array([x, y, z]))


def main() -> None:
    """Print the stroke analysis for the design on the command line."""
    parser = argparse.ArgumentParser(
        description="Analyze tripod strokes across neutral knee angles."
    )
    add_design_arguments(parser)
    arguments = parser.parse_args()
    design = parse_design_arguments(arguments)
    geometries = (
        [design.geometry]
        if arguments.neutral_knee_angle is not None
        else [
            replace(design.geometry, neutral_knee_angle=math.radians(angle))
            for angle in NEUTRAL_KNEE_ANGLES
        ]
    )

    total_mass = f"{design.geometry.total_mass * 1000:.0f} g"
    stroke_yaw = f"{math.degrees(STROKE_YAW):.0f} deg"
    print(f"Design {design.name}, total mass {total_mass}.")
    print("Knee torque is shown as a percentage of SG90 stall torque.")
    print(f"Strokes are {STROKE_LENGTH * 1000:.0f} mm or {stroke_yaw}.\n")
    for motion_name in ANALYZED_MOTION_NAMES:
        print(f"Tripod stroke: {motion_name}")
        print("  " + " | ".join(COLUMN_HEADINGS))
        for geometry in geometries:
            analysis = analyze_stroke(geometry, MOTION_STROKES[motion_name])
            stall_fraction = (
                analysis.knee_torque_max / geometry.servo_stall_torque
            )
            hip_angle_text = (
                f"{math.degrees(analysis.hip_angle_max):.1f}"
                if analysis.hip_angle_max <= HIP_RANGE[1]
                else "out of range"
            )
            values = (
                f"{math.degrees(geometry.neutral_knee_angle):.0f}",
                f"{100 * stall_fraction:.0f}",
                hip_angle_text,
                f"{analysis.level_slip_max * 1000:.2f}",
                f"{analysis.bob_max * 1000:.2f}",
                f"{math.degrees(analysis.tilt_max):.2f}",
            )
            cells = [
                value.rjust(len(heading))
                for value, heading in zip(values, COLUMN_HEADINGS)
            ]
            print("  " + " | ".join(cells))
        print()
