import math

from benjamin.geometry import (
    TRIPODS,
    HexapodGeometry,
    compute_leg_joint_angles,
    compute_neutral_foot_position,
    list_leg_mounts,
)


def test_neutral_foot_inverts_to_neutral_joint_angles() -> None:
    geometry = HexapodGeometry()
    for leg_mount in list_leg_mounts(geometry):
        foot = compute_neutral_foot_position(geometry, leg_mount)
        hip_angle, knee_angle = compute_leg_joint_angles(
            geometry,
            leg_mount,
            foot[0],
            foot[1],
        )
        assert math.isclose(hip_angle, 0.0, abs_tol=1e-9)
        assert math.isclose(
            knee_angle,
            geometry.neutral_knee_angle,
            abs_tol=1e-9,
        )


def test_right_legs_mirror_left_legs() -> None:
    leg_mounts = {
        leg_mount.name: leg_mount
        for leg_mount in list_leg_mounts(HexapodGeometry())
    }
    for position_name in ("back", "front", "middle"):
        left = leg_mounts[f"left_{position_name}"]
        right = leg_mounts[f"right_{position_name}"]
        assert (right.x, right.y) == (left.x, -left.y)
        assert right.outward_yaw == -left.outward_yaw
        assert right.drumstick_side == -left.drumstick_side


def test_tripods_name_every_leg_once() -> None:
    tripod_leg_names = [name for tripod in TRIPODS for name in tripod]
    leg_names = [
        leg_mount.name for leg_mount in list_leg_mounts(HexapodGeometry())
    ]
    assert sorted(tripod_leg_names) == sorted(leg_names)
