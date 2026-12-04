"""
Benjamin's MuJoCo model, generated from its geometry.

Each leg's local x axis points away from the body, and a knee angle of 0 puts
the foot directly below the knee axis.
"""

import math
import xml.etree.ElementTree as ElementTree

import mujoco

from benjamin.geometry import (
    HIP_RANGE,
    KNEE_RANGE,
    HexapodGeometry,
    LegMount,
    list_leg_mounts,
)

DRUMSTICK_OUTLINE = (
    (-0.018, 0.0),
    (0.05, 0.0),
    (0.0445, -0.0226),
    (0.0364, -0.0526),
    (0.0183, -0.0826),
)
FOOT_MASS = 0.0001
NEUTRAL_KEYFRAME_NAME = "neutral"
PAYLOAD_HALF_SIZE = (0.034, 0.027, 0.008)
SERVO_BELOW_TABS = 0.0159
SERVO_HEIGHT = 0.0227
SERVO_LENGTH = 0.0222
SERVO_POSITION_GAIN = 3.5
SERVO_SHAFT_OFFSET = 0.005375
SERVO_WIDTH = 0.0118
SIMULATION_TIMESTEP = 0.002
THIGH_BOTTOM_BELOW_KNEE = 0.01595
THIGH_HEIGHT = 0.0259
THIGH_INWARD_EXTENT = 0.0205
THIGH_OUTWARD_EXTENT = 0.02325
TORSO_BODY_NAME = "torso"


def add_drumstick(
    thigh: ElementTree.Element,
    geometry: HexapodGeometry,
    leg_mount: LegMount,
) -> None:
    """
    Add a drumstick that pitches about the knee, built from acrylic capsules.

    Args:
        thigh: The thigh body that carries the knee.
        geometry: Benjamin's dimensions.
        leg_mount: The leg to add the drumstick to.
    """
    knee_to_foot_length = geometry.knee_to_foot_length
    drumstick = ElementTree.SubElement(
        thigh,
        "body",
        name=name_leg_part(leg_mount, "drumstick"),
        pos=format_numbers(
            geometry.thigh_length,
            leg_mount.drumstick_side * geometry.drumstick_plane_offset,
            geometry.knee_height,
        ),
    )
    ElementTree.SubElement(
        drumstick,
        "joint",
        axis="0 -1 0",
        name=name_leg_part(leg_mount, "knee"),
        range=format_numbers(*KNEE_RANGE),
    )
    outline = [*DRUMSTICK_OUTLINE, (0.0, -knee_to_foot_length)]
    for (start_x, start_z), (end_x, end_z) in zip(outline, outline[1:]):
        ElementTree.SubElement(
            drumstick,
            "geom",
            fromto=format_numbers(start_x, 0, start_z, end_x, 0, end_z),
            mass=format_numbers(geometry.drumstick_mass / (len(outline) - 1)),
            size=format_numbers(geometry.acrylic_thickness / 2),
            type="capsule",
        )
    add_foot(drumstick, geometry, leg_mount, -knee_to_foot_length)


def add_foot(
    body: ElementTree.Element,
    geometry: HexapodGeometry,
    leg_mount: LegMount,
    foot_z: float,
) -> None:
    """
    Add the foot's contact sphere and site.

    Args:
        body: The body that carries the foot.
        geometry: Benjamin's dimensions.
        leg_mount: The leg the foot belongs to.
        foot_z: The foot center's z position in the body frame.
    """
    ElementTree.SubElement(
        body,
        "geom",
        contype="1",
        mass=format_numbers(FOOT_MASS),
        name=name_leg_part(leg_mount, "foot"),
        pos=format_numbers(0, 0, foot_z),
        rgba="0.9 0.3 0.2 1",
        size=format_numbers(geometry.foot_radius),
        type="sphere",
    )
    ElementTree.SubElement(
        body,
        "site",
        name=name_leg_part(leg_mount, "foot"),
        pos=format_numbers(0, 0, foot_z),
    )


def add_hip_servo(
    torso: ElementTree.Element,
    geometry: HexapodGeometry,
    leg_mount: LegMount,
) -> None:
    """
    Add an SG90 hanging through the plate, its shaft at the outer end.

    Args:
        torso: The torso body.
        geometry: Benjamin's dimensions.
        leg_mount: The leg whose hip servo to add.
    """
    plate_half_thickness = geometry.acrylic_thickness / 2
    servo_x = leg_mount.x - SERVO_SHAFT_OFFSET * math.cos(
        leg_mount.outward_yaw
    )
    servo_y = leg_mount.y - SERVO_SHAFT_OFFSET * math.sin(
        leg_mount.outward_yaw
    )
    ElementTree.SubElement(
        torso,
        "geom",
        {"class": "servo"},
        contype="1",
        euler=format_numbers(0, 0, leg_mount.outward_yaw),
        name=name_leg_part(leg_mount, "hip_servo"),
        pos=format_numbers(
            servo_x,
            servo_y,
            plate_half_thickness + SERVO_HEIGHT / 2 - SERVO_BELOW_TABS,
        ),
        size=format_numbers(
            SERVO_LENGTH / 2,
            SERVO_WIDTH / 2,
            SERVO_HEIGHT / 2,
        ),
    )


def add_leg(
    torso: ElementTree.Element,
    geometry: HexapodGeometry,
    leg_mount: LegMount,
) -> None:
    """
    Add a thigh (hip yaw) and a drumstick (knee pitch).

    Args:
        torso: The torso body.
        geometry: Benjamin's dimensions.
        leg_mount: The leg to add.
    """
    plate_half_thickness = geometry.acrylic_thickness / 2
    thigh_bottom = geometry.knee_height - THIGH_BOTTOM_BELOW_KNEE
    thigh_center_x = (
        geometry.thigh_length
        + (THIGH_OUTWARD_EXTENT - THIGH_INWARD_EXTENT) / 2
    )
    knee_servo_y = leg_mount.drumstick_side * (
        plate_half_thickness + SERVO_HEIGHT / 2 - SERVO_BELOW_TABS
    )

    thigh = ElementTree.SubElement(
        torso,
        "body",
        euler=format_numbers(0, 0, leg_mount.outward_yaw),
        name=name_leg_part(leg_mount, "thigh"),
        pos=format_numbers(leg_mount.x, leg_mount.y, plate_half_thickness),
    )
    ElementTree.SubElement(
        thigh,
        "joint",
        axis="0 0 1",
        name=name_leg_part(leg_mount, "hip"),
        range=format_numbers(*HIP_RANGE),
    )
    ElementTree.SubElement(
        thigh,
        "geom",
        mass=format_numbers(geometry.thigh_mass),
        pos=format_numbers(thigh_center_x, 0, thigh_bottom + THIGH_HEIGHT / 2),
        size=format_numbers(
            (THIGH_OUTWARD_EXTENT + THIGH_INWARD_EXTENT) / 2,
            plate_half_thickness,
            THIGH_HEIGHT / 2,
        ),
        type="box",
    )
    ElementTree.SubElement(
        thigh,
        "geom",
        {"class": "servo"},
        pos=format_numbers(
            geometry.thigh_length + SERVO_SHAFT_OFFSET,
            knee_servo_y,
            geometry.knee_height,
        ),
        size=format_numbers(
            SERVO_LENGTH / 2,
            SERVO_HEIGHT / 2,
            SERVO_WIDTH / 2,
        ),
    )

    add_drumstick(thigh, geometry, leg_mount)


def build_model(geometry: HexapodGeometry) -> mujoco.MjModel:
    """
    Build Benjamin's MuJoCo model.

    Args:
        geometry: Benjamin's dimensions.

    Returns:
        The compiled model.
    """
    plate_half_thickness = geometry.acrylic_thickness / 2
    leg_mounts = list_leg_mounts(geometry)

    root = ElementTree.Element("mujoco", model="benjamin")
    ElementTree.SubElement(root, "compiler", angle="radian", autolimits="true")
    ElementTree.SubElement(
        root,
        "option",
        integrator="implicitfast",
        timestep=format_numbers(SIMULATION_TIMESTEP),
    )
    ElementTree.SubElement(root, "statistic", center="0 0 0.05", extent="0.3")

    default = ElementTree.SubElement(root, "default")
    ElementTree.SubElement(
        default,
        "geom",
        conaffinity="0",
        contype="0",
        friction="0.7 0.005 0.0001",
        rgba="0.65 0.8 0.9 0.7",
    )
    ElementTree.SubElement(
        default,
        "joint",
        armature="0.0005",
        damping=format_numbers(
            geometry.servo_stall_torque / geometry.servo_speed
        ),
    )
    ElementTree.SubElement(
        default,
        "position",
        forcerange=format_numbers(
            -geometry.servo_stall_torque,
            geometry.servo_stall_torque,
        ),
        kp=format_numbers(SERVO_POSITION_GAIN),
    )
    servo_default = ElementTree.SubElement(
        default,
        "default",
        {"class": "servo"},
    )
    ElementTree.SubElement(
        servo_default,
        "geom",
        mass=format_numbers(geometry.servo_mass),
        rgba="0.1 0.1 0.1 1",
        type="box",
    )

    asset = ElementTree.SubElement(root, "asset")
    ElementTree.SubElement(
        asset,
        "texture",
        builtin="checker",
        height="300",
        mark="edge",
        markrgb="0.8 0.8 0.8",
        name="grid",
        rgb1="0.2 0.3 0.4",
        rgb2="0.1 0.2 0.3",
        type="2d",
        width="300",
    )
    ElementTree.SubElement(
        asset,
        "material",
        name="grid",
        texrepeat="10 10",
        texture="grid",
        texuniform="true",
    )

    worldbody = ElementTree.SubElement(root, "worldbody")
    ElementTree.SubElement(
        worldbody,
        "light",
        diffuse="0.8 0.8 0.8",
        directional="true",
        pos="0 0 1",
    )
    ElementTree.SubElement(
        worldbody,
        "geom",
        conaffinity="1",
        contype="1",
        material="grid",
        name="floor",
        size="0 0 0.05",
        type="plane",
    )

    torso = ElementTree.SubElement(
        worldbody,
        "body",
        name=TORSO_BODY_NAME,
        pos=format_numbers(0, 0, geometry.neutral_torso_height),
    )
    ElementTree.SubElement(torso, "freejoint", name="root")
    ElementTree.SubElement(
        torso,
        "geom",
        contype="1",
        mass=format_numbers(geometry.plate_mass),
        name="body_plate",
        size=format_numbers(geometry.plate_radius, plate_half_thickness),
        type="cylinder",
    )
    ElementTree.SubElement(
        torso,
        "geom",
        mass=format_numbers(geometry.payload_mass),
        name="payload",
        pos=format_numbers(0, 0, plate_half_thickness + PAYLOAD_HALF_SIZE[2]),
        rgba="0.1 0.4 0.7 1",
        size=format_numbers(*PAYLOAD_HALF_SIZE),
        type="box",
    )

    for leg_mount in leg_mounts:
        add_hip_servo(torso, geometry, leg_mount)
        add_leg(torso, geometry, leg_mount)

    actuator = ElementTree.SubElement(root, "actuator")
    for leg_mount in leg_mounts:
        for joint_kind, joint_range in (
            ("hip", HIP_RANGE),
            ("knee", KNEE_RANGE),
        ):
            ElementTree.SubElement(
                actuator,
                "position",
                ctrlrange=format_numbers(*joint_range),
                joint=name_leg_part(leg_mount, joint_kind),
                name=name_leg_part(leg_mount, joint_kind),
            )

    knee_angle = geometry.neutral_knee_angle
    neutral_joint_targets = [0.0, knee_angle] * len(leg_mounts)
    keyframe = ElementTree.SubElement(root, "keyframe")
    ElementTree.SubElement(
        keyframe,
        "key",
        ctrl=format_numbers(*neutral_joint_targets),
        name=NEUTRAL_KEYFRAME_NAME,
        qpos=format_numbers(
            0,
            0,
            geometry.neutral_torso_height,
            1,
            0,
            0,
            0,
            *neutral_joint_targets,
        ),
    )

    return mujoco.MjModel.from_xml_string(
        ElementTree.tostring(root, encoding="unicode")
    )


def format_numbers(*values: float) -> str:
    """
    Format numbers as a space-separated MJCF attribute value.

    Args:
        *values: The numbers to format.

    Returns:
        The attribute value.
    """
    return " ".join(f"{value:.6g}" for value in values)


def name_leg_part(leg_mount: LegMount, part: str) -> str:
    """
    Name one of a leg's MJCF elements.

    Args:
        leg_mount: The leg the element belongs to.
        part: The element's part name, such as `foot` or `knee`.

    Returns:
        The element's name, such as `left_front_foot`.
    """
    return f"{leg_mount.name}_{part}"


def reset_to_neutral_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """
    Reset the simulation to the neutral keyframe.

    Args:
        model: A model from `build_model`.
        data: The simulation state to reset.
    """
    keyframe_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_KEY,
        NEUTRAL_KEYFRAME_NAME,
    )
    mujoco.mj_resetDataKeyframe(model, data, keyframe_id)
