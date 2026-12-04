"""Gymnasium environment for learning to walk Benjamin in MuJoCo."""

import math
from typing import Any, override

import gymnasium
import mujoco
import numpy as np
from numpy.typing import NDArray

from benjamin.geometry import (
    FloatArray,
    HexapodGeometry,
    PlanarPose,
    list_leg_mounts,
)
from benjamin.model import (
    TORSO_BODY_NAME,
    build_model,
    name_leg_part,
    reset_to_neutral_pose,
)

CONTROL_CHANGE_WEIGHT = 0.5
CONTROL_PERIOD = 0.02
EPISODE_STEP_MAX = 1000
FORWARD_VELOCITY_WEIGHT = 10.0
INITIAL_JOINT_NOISE = 0.02
SLIP_SPEED_WEIGHT = 10.0
UPRIGHT_MIN = 0.5


class HexapodEnvironment(gymnasium.Env[FloatArray, FloatArray]):
    """Walk along +x while penalizing foot slip and jerky servo commands."""

    def __init__(self, geometry: HexapodGeometry | None = None) -> None:
        """
        Build the MuJoCo model and the action and observation spaces.

        Args:
            geometry: Benjamin's dimensions.
        """
        super().__init__()
        self.geometry = geometry or HexapodGeometry()
        self.model = build_model(self.geometry)
        self.data = mujoco.MjData(self.model)
        self.substep_count = round(CONTROL_PERIOD / self.model.opt.timestep)
        self.control_change_max = self.geometry.servo_speed * CONTROL_PERIOD
        control_range = np.asarray(
            self.model.actuator_ctrlrange,
            dtype=np.float64,
        )
        self.control_centers = control_range.mean(axis=1)
        self.control_half_spans = (
            control_range[:, 1] - control_range[:, 0]
        ) / 2
        foot_names = [
            name_leg_part(leg_mount, "foot")
            for leg_mount in list_leg_mounts(self.geometry)
        ]
        self.foot_geom_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in foot_names
            ]
        )
        self.foot_site_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
                for name in foot_names
            ]
        )
        self.torso_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            TORSO_BODY_NAME,
        )
        actuated_joint_ids = self.model.actuator_trnid[:, 0]
        self.actuated_qpos_indices = np.asarray(
            self.model.jnt_qposadr[actuated_joint_ids]
        )
        self.previous_controls = np.zeros(self.model.nu)
        self.step_count = 0

        self.action_space = gymnasium.spaces.Box(
            -1.0,
            1.0,
            shape=(self.model.nu,),
            dtype=np.float64,
        )
        self.observation_space = gymnasium.spaces.Box(
            -np.inf,
            np.inf,
            shape=self.build_observation().shape,
            dtype=np.float64,
        )

    def build_observation(self) -> FloatArray:
        """
        Collect the body pose, joint states, velocities, and last controls.

        Returns:
            The observation vector.
        """
        return np.concatenate(
            [self.data.qpos[2:], self.data.qvel, self.previous_controls]
        )

    def find_feet_in_contact(self) -> NDArray[np.bool_]:
        """
        Find which feet touch something.

        Returns:
            One flag per leg, in `list_leg_mounts` order.
        """
        contact_geom_ids = np.asarray(self.data.contact.geom[: self.data.ncon])
        return np.isin(self.foot_geom_ids, contact_geom_ids)

    @override
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[FloatArray, dict[str, Any]]:
        """
        Reset to the neutral pose with slightly perturbed joints.

        Args:
            seed: Seed for the joint perturbation.
            options: Unused; required by Gymnasium.

        Returns:
            The first observation and an empty information dictionary.
        """
        super().reset(seed=seed)
        reset_to_neutral_pose(self.model, self.data)
        self.data.qpos[self.actuated_qpos_indices] += self.np_random.uniform(
            -INITIAL_JOINT_NOISE,
            INITIAL_JOINT_NOISE,
            self.model.nu,
        )
        self.data.ctrl[:] = self.data.qpos[self.actuated_qpos_indices]
        mujoco.mj_forward(self.model, self.data)
        self.previous_controls = self.data.ctrl.copy()
        self.step_count = 0
        return self.build_observation(), {}

    @override
    def step(
        self,
        action: FloatArray,
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """
        Step with actions in [-1, 1], scaled to each servo's range.

        Args:
            action: One value per servo; -1 and 1 are the range limits.

        Returns:
            The observation, reward, end flags, and information.
        """
        return self.step_toward_joint_targets(
            self.control_centers
            + self.control_half_spans * np.clip(action, -1.0, 1.0)
        )

    def step_toward_joint_targets(
        self,
        joint_targets: FloatArray,
    ) -> tuple[FloatArray, float, bool, bool, dict[str, Any]]:
        """
        Step toward servo targets, rate-limited to the SG90's speed.

        Args:
            joint_targets: Servo target angles, one per actuator.

        Returns:
            The observation, reward, end flags, and information.
        """
        control_changes = np.clip(
            joint_targets - self.previous_controls,
            -self.control_change_max,
            self.control_change_max,
        )
        controls = self.previous_controls + control_changes
        self.data.ctrl[:] = controls

        x_before, _, _ = self.planar_pose
        feet_before = self.data.site_xpos[self.foot_site_ids, :2].copy()
        feet_in_contact_before = self.find_feet_in_contact()
        for _ in range(self.substep_count):
            mujoco.mj_step(self.model, self.data)
        planted_feet = feet_in_contact_before & self.find_feet_in_contact()
        foot_displacements = np.linalg.norm(
            self.data.site_xpos[self.foot_site_ids, :2] - feet_before,
            axis=1,
        )
        slip_distance = float(foot_displacements[planted_feet].sum())

        x_after, _, _ = self.planar_pose
        forward_velocity = (x_after - x_before) / CONTROL_PERIOD
        slip_speed = slip_distance / CONTROL_PERIOD
        reward = (
            FORWARD_VELOCITY_WEIGHT * forward_velocity
            - SLIP_SPEED_WEIGHT * slip_speed
            - CONTROL_CHANGE_WEIGHT * float(np.sum(np.square(control_changes)))
        )

        self.previous_controls = controls
        self.step_count += 1
        terminated = self.torso_upright < UPRIGHT_MIN
        truncated = self.step_count >= EPISODE_STEP_MAX
        information = {"slip_distance": slip_distance}
        return (
            self.build_observation(),
            reward,
            terminated,
            truncated,
            information,
        )

    @property
    def planar_pose(self) -> PlanarPose:
        """The torso's world x, y, and yaw."""
        quaternion = self.data.qpos[3:7]
        yaw = math.atan2(
            2
            * (quaternion[0] * quaternion[3] + quaternion[1] * quaternion[2]),
            1 - 2 * (quaternion[2] ** 2 + quaternion[3] ** 2),
        )
        return float(self.data.qpos[0]), float(self.data.qpos[1]), yaw

    @property
    def torso_upright(self) -> float:
        """The z component of the torso's up axis; 1 when level."""
        return float(self.data.xmat[self.torso_id][8])
