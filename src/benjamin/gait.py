"""
Scripted tripod gait for comparing leg designs.

The gait is open-loop: each foot follows a planned path in the body frame,
converted to servo angles by the leg's inverse kinematics. The body is free, so
how far it actually travels, and how much the planted feet slip, shows how well
each design supports that motion.
"""

import math
from dataclasses import dataclass

import numpy as np

from benjamin.environment import CONTROL_PERIOD, HexapodEnvironment
from benjamin.geometry import (
    KNEE_RANGE,
    MOTION_STROKES,
    TRIPODS,
    FloatArray,
    HexapodGeometry,
    LegMount,
    PlanarPose,
    compute_leg_joint_angles,
    compute_neutral_foot_position,
    list_leg_mounts,
)

DUTY_FACTOR = 0.6
GAIT_PERIOD = 1.0
LIFT_HEIGHT = 0.015
MOTION_DURATION = 4.0
MOTIONS = tuple(MOTION_STROKES.items())
SWING_TRAVEL_FRACTION = 0.7


@dataclass
class MotionResult:
    """
    What one motion has achieved so far.

    Attributes:
        start_pose: The body's planar pose when the motion began.
        slip_distance: Total planted-foot slip during the motion.
    """

    start_pose: PlanarPose
    slip_distance: float = 0.0


class GaitRunner:
    """Step the scripted gait through each motion, reporting what it did."""

    def __init__(self, environment: HexapodEnvironment) -> None:
        """
        Reset the environment and start the first motion.

        Args:
            environment: The environment to walk in.
        """
        super().__init__()
        self.environment = environment
        self.gait_time = 0.0
        self.leg_mounts = list_leg_mounts(environment.geometry)
        self.lift_knee_angle = compute_lift_knee_angle(environment.geometry)
        self.motion_index = 0
        self.neutral_feet = [
            compute_neutral_foot_position(environment.geometry, leg_mount)
            for leg_mount in self.leg_mounts
        ]
        environment.reset(seed=0)
        self.result = MotionResult(start_pose=environment.planar_pose)

    def report(self) -> None:
        """Print the current motion's planned and achieved displacement."""
        motion_name, stroke = MOTIONS[self.motion_index]
        stroke_count = MOTION_DURATION / (GAIT_PERIOD * DUTY_FACTOR)
        start_x, start_y, start_yaw = self.result.start_pose
        end_x, end_y, end_yaw = self.environment.planar_pose
        planned_x, planned_y, planned_yaw = (
            stroke_count * component for component in stroke
        )
        planned = format_planar_pose((planned_x, planned_y, planned_yaw))
        achieved = format_planar_pose(
            (
                end_x - start_x,
                end_y - start_y,
                math.remainder(end_yaw - start_yaw, math.tau),
            )
        )
        slip = f"planted-foot slip {self.result.slip_distance * 1000:.0f} mm"
        summary = f"planned {planned}; achieved {achieved}; {slip}"
        print(f"{motion_name:>10}: {summary}")

    def step(self) -> None:
        """Advance the gait by one control period."""
        motion_index = int(self.gait_time // MOTION_DURATION) % len(MOTIONS)
        if motion_index != self.motion_index:
            self.report()
            self.motion_index = motion_index
            self.result = MotionResult(start_pose=self.environment.planar_pose)
        _, stroke = MOTIONS[motion_index]
        joint_targets = compute_joint_targets(
            self.environment.geometry,
            self.leg_mounts,
            self.neutral_feet,
            stroke,
            self.gait_time,
            self.lift_knee_angle,
        )
        _, _, terminated, _, information = (
            self.environment.step_toward_joint_targets(joint_targets)
        )
        self.result.slip_distance += information["slip_distance"]
        if terminated:
            print("The robot tipped over; resetting.")
            self.environment.reset(seed=0)
            self.result.start_pose = self.environment.planar_pose
        self.gait_time += CONTROL_PERIOD


def compute_joint_targets(
    geometry: HexapodGeometry,
    leg_mounts: list[LegMount],
    neutral_feet: list[FloatArray],
    stroke: PlanarPose,
    gait_time: float,
    lift_knee_angle: float,
) -> FloatArray:
    """
    Find every servo's target angle at a moment in the gait.

    Args:
        geometry: Benjamin's dimensions.
        leg_mounts: The legs, in actuator order.
        neutral_feet: Each leg's body-frame foot position in the neutral pose.
        stroke: The body's planar displacement over one stance.
        gait_time: Time since the gait started.
        lift_knee_angle: The knee rotation from `compute_lift_knee_angle`.

    Returns:
        Hip and knee targets, interleaved leg by leg.
    """
    joint_targets: list[float] = []
    for leg_mount, neutral_foot in zip(leg_mounts, neutral_feet):
        tripod_phase = 0.0 if leg_mount.name in TRIPODS[0] else 0.5
        phase = (gait_time / GAIT_PERIOD + tripod_phase) % 1.0
        if phase < DUTY_FACTOR:
            hip_angle, knee_angle = compute_leg_joint_angles(
                geometry,
                leg_mount,
                *compute_stance_foot(
                    neutral_foot,
                    stroke,
                    phase / DUTY_FACTOR,
                ),
            )
        else:
            swing_progress = (phase - DUTY_FACTOR) / (1 - DUTY_FACTOR)
            liftoff_hip_angle, liftoff_knee_angle = compute_leg_joint_angles(
                geometry,
                leg_mount,
                *compute_stance_foot(neutral_foot, stroke, 1.0),
            )
            touchdown_hip_angle, touchdown_knee_angle = (
                compute_leg_joint_angles(
                    geometry,
                    leg_mount,
                    *compute_stance_foot(neutral_foot, stroke, 0.0),
                )
            )
            blend = (
                1
                - math.cos(
                    math.pi * min(swing_progress / SWING_TRAVEL_FRACTION, 1.0)
                )
            ) / 2
            hip_angle = (
                liftoff_hip_angle
                + (touchdown_hip_angle - liftoff_hip_angle) * blend
            )
            knee_angle = (
                liftoff_knee_angle
                + (touchdown_knee_angle - liftoff_knee_angle) * blend
            )
            knee_angle += lift_knee_angle * math.sin(math.pi * swing_progress)
        joint_targets.extend((hip_angle, min(knee_angle, KNEE_RANGE[1])))
    return np.array(joint_targets)


def compute_lift_knee_angle(geometry: HexapodGeometry) -> float:
    """
    Find the extra outward knee rotation that lifts the foot.

    Args:
        geometry: Benjamin's dimensions.

    Returns:
        The rotation that raises the foot by `LIFT_HEIGHT`.
    """
    neutral = geometry.neutral_knee_angle
    lifted_cosine = (
        math.cos(neutral) - LIFT_HEIGHT / geometry.knee_to_foot_length
    )
    return math.acos(lifted_cosine) - neutral


def compute_stance_foot(
    neutral_foot: FloatArray,
    stroke: PlanarPose,
    stance_progress: float,
) -> tuple[float, float]:
    """
    Find the body-frame position of a planted foot.

    Args:
        neutral_foot: The foot's body-frame position in the neutral pose.
        stroke: The body's planar displacement over one stance.
        stance_progress: 0 at touchdown, rising to 1 at liftoff.

    Returns:
        The foot's body-frame (x, y) position.
    """
    offset = 0.5 - stance_progress
    x_offset, y_offset, yaw_offset = (
        offset * component for component in stroke
    )
    cosine, sine = math.cos(yaw_offset), math.sin(yaw_offset)
    x = neutral_foot[0] + x_offset
    y = neutral_foot[1] + y_offset
    return cosine * x - sine * y, sine * x + cosine * y


def format_planar_pose(pose: PlanarPose) -> str:
    """
    Format a planar pose in millimeters and degrees.

    Args:
        pose: The pose to format.

    Returns:
        The formatted pose.
    """
    x, y, yaw = pose
    distances = f"{x * 1000:+.0f} mm, {y * 1000:+.0f} mm"
    return f"{distances}, {math.degrees(yaw):+.0f} deg"


def run_gait(environment: HexapodEnvironment, duration: float) -> None:
    """
    Walk the scripted gait without a viewer, printing each motion.

    Args:
        environment: The environment to walk in.
        duration: Time to walk.
    """
    gait_runner = GaitRunner(environment)
    while gait_runner.gait_time < duration:
        gait_runner.step()
    gait_runner.report()
