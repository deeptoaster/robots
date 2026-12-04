"""
Benjamin's dimensions, leg layout, and leg kinematics.

Throughout the package, lengths are in meters, masses in kilograms, angles in
radians, times in seconds, and torques in newton meters; only printed output
uses millimeters and degrees. The body's x axis points forward, toward one of
the plate's flat edges. Dimensions are measured from the current parts, except
those marked as estimated, which depend on the SG90 and horn stack-up or on
which end of each hip servo its shaft sits.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
PlanarPose = tuple[float, float, float]

HIP_RANGE = (-1.05, 1.05)
KNEE_RANGE = (-0.5, 1.5)
STROKE_LENGTH = 0.03
STROKE_YAW = math.radians(10)
MOTION_STROKES: dict[str, PlanarPose] = {
    "forward": (STROKE_LENGTH, 0.0, 0.0),
    "backward": (-STROKE_LENGTH, 0.0, 0.0),
    "left": (0.0, STROKE_LENGTH, 0.0),
    "right": (0.0, -STROKE_LENGTH, 0.0),
    "turn left": (0.0, 0.0, STROKE_YAW),
    "turn right": (0.0, 0.0, -STROKE_YAW),
}
TRIPODS = (
    ("left_back", "left_front", "right_middle"),
    ("left_middle", "right_back", "right_front"),
)


@dataclass(frozen=True)
class HexapodGeometry:
    """
    Benjamin's dimensions, masses, servo specifications, and neutral pose.

    Attributes:
        acrylic_thickness: Thickness of the plate, thighs, and drumsticks.
        corner_hip_forward: Forward offset of the corner hip axes.
        corner_hip_lateral: Estimated lateral offset of the corner hip axes.
        drumstick_mass: Mass of one drumstick.
        drumstick_plane_offset: Estimated thigh-to-drumstick mid-plane offset.
        foot_radius: Radius of the rounded drumstick tip.
        knee_height: Estimated knee axis height above the plate's top face.
        knee_to_foot_length: Knee axis to foot center at a knee angle of 0.
        middle_hip_lateral: Estimated lateral offset of the middle hip axes.
        neutral_knee_angle: Neutral knee angle; 0 puts the foot below the knee.
        payload_mass: Estimated mass of the Arduino, battery, and wiring.
        plate_mass: Mass of the body plate.
        plate_radius: Radius of the round body plate.
        servo_mass: Mass of one SG90.
        servo_speed: No-load speed of an SG90.
        servo_stall_torque: Stall torque of an SG90.
        thigh_length: Horizontal offset from the hip axis to the knee axis.
        thigh_mass: Mass of one thigh.
    """

    acrylic_thickness: float = 0.00476
    corner_hip_forward: float = 0.055
    corner_hip_lateral: float = 0.03675
    drumstick_mass: float = 0.0113
    drumstick_plane_offset: float = 0.0133
    foot_radius: float = 0.002
    knee_height: float = 0.028
    knee_to_foot_length: float = 0.1013
    middle_hip_lateral: float = 0.05925
    neutral_knee_angle: float = math.radians(17)
    payload_mass: float = 0.10
    plate_mass: float = 0.0876
    plate_radius: float = 0.0763
    servo_mass: float = 0.009
    servo_speed: float = 10.5
    servo_stall_torque: float = 0.176
    thigh_length: float = 0.0
    thigh_mass: float = 0.0047

    @property
    def neutral_torso_height(self) -> float:
        """Height of the torso origin above the ground in the neutral pose."""
        knee_drop = self.knee_to_foot_length * math.cos(
            self.neutral_knee_angle
        )
        return (
            self.foot_radius
            + knee_drop
            - self.knee_height
            - self.acrylic_thickness / 2
        )

    @property
    def total_mass(self) -> float:
        """Mass of the whole robot."""
        leg_mass = 2 * self.servo_mass + self.drumstick_mass + self.thigh_mass
        return self.plate_mass + self.payload_mass + 6 * leg_mass


@dataclass(frozen=True)
class LegMount:
    """
    A hip yaw axis on the body plate and the leg's outward direction.

    Attributes:
        drumstick_side: `1.0` or `-1.0`, the drumstick's side of the thigh.
        name: The leg's name, such as `left_front`.
        outward_yaw: The leg's outward direction in the body frame.
        x: The hip axis's body-frame x position.
        y: The hip axis's body-frame y position.
    """

    drumstick_side: float
    name: str
    outward_yaw: float
    x: float
    y: float


def compute_in_plane_distance(
    geometry: HexapodGeometry,
    leg_mount: LegMount,
    foot_x: float,
    foot_y: float,
) -> float:
    """
    Find the hip-axis-to-foot distance within the drumstick's plane.

    Args:
        geometry: Benjamin's dimensions.
        leg_mount: The leg to measure from.
        foot_x: The foot's body-frame x position.
        foot_y: The foot's body-frame y position.

    Returns:
        The distance, or 0 if the foot is nearer than the plane offset.
    """
    radial_squared = (
        (foot_x - leg_mount.x) ** 2
        + (foot_y - leg_mount.y) ** 2
        - geometry.drumstick_plane_offset**2
    )
    return math.sqrt(max(radial_squared, 0.0))


def compute_leg_joint_angles(
    geometry: HexapodGeometry,
    leg_mount: LegMount,
    foot_x: float,
    foot_y: float,
) -> tuple[float, float]:
    """
    Find (hip, knee) angles for a horizontal body-frame foot position.

    Args:
        geometry: Benjamin's dimensions.
        leg_mount: The leg to move.
        foot_x: The foot's body-frame x position.
        foot_y: The foot's body-frame y position.

    Returns:
        The hip and knee angles.
    """
    in_plane_distance = compute_in_plane_distance(
        geometry,
        leg_mount,
        foot_x,
        foot_y,
    )
    plane_offset = leg_mount.drumstick_side * geometry.drumstick_plane_offset
    hip_angle = (
        math.atan2(foot_y - leg_mount.y, foot_x - leg_mount.x)
        - math.atan2(plane_offset, in_plane_distance)
        - leg_mount.outward_yaw
    )
    knee_sine = (
        in_plane_distance - geometry.thigh_length
    ) / geometry.knee_to_foot_length
    return math.remainder(hip_angle, math.tau), math.asin(
        max(-1.0, min(1.0, knee_sine))
    )


def compute_neutral_foot_position(
    geometry: HexapodGeometry,
    leg_mount: LegMount,
) -> FloatArray:
    """
    Find the body-frame foot position in the neutral pose.

    Args:
        geometry: Benjamin's dimensions.
        leg_mount: The leg whose foot to place.

    Returns:
        The foot's body-frame (x, y, z) position.
    """
    outward = geometry.thigh_length + geometry.knee_to_foot_length * math.sin(
        geometry.neutral_knee_angle
    )
    sideways = leg_mount.drumstick_side * geometry.drumstick_plane_offset
    knee_drop = geometry.knee_to_foot_length * math.cos(
        geometry.neutral_knee_angle
    )
    cosine = math.cos(leg_mount.outward_yaw)
    sine = math.sin(leg_mount.outward_yaw)
    return np.array(
        [
            leg_mount.x + outward * cosine - sideways * sine,
            leg_mount.y + outward * sine + sideways * cosine,
            geometry.acrylic_thickness / 2 + geometry.knee_height - knee_drop,
        ]
    )


def list_leg_mounts(geometry: HexapodGeometry) -> list[LegMount]:
    """
    List the six legs, mirror-symmetric about the body's x axis.

    Args:
        geometry: Benjamin's dimensions.

    Returns:
        The left legs, then the right, each mirroring its partner.
    """
    leg_mounts: list[LegMount] = []
    for side_name, side_sign in (("left", 1.0), ("right", -1.0)):
        for position_name, position_sign in (
            ("back", -1.0),
            ("front", 1.0),
            ("middle", 0.0),
        ):
            lateral = (
                geometry.middle_hip_lateral
                if position_sign == 0
                else geometry.corner_hip_lateral
            )
            leg_mounts.append(
                LegMount(
                    drumstick_side=side_sign,
                    name=f"{side_name}_{position_name}",
                    outward_yaw=side_sign * math.pi / 2,
                    x=position_sign * geometry.corner_hip_forward,
                    y=side_sign * lateral,
                )
            )
    return leg_mounts
