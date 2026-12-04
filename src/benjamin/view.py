"""Command-line MuJoCo viewer for Benjamin's designs, gait, and policies."""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

from benjamin.designs import (
    DESIGN_FILE_NAME,
    Design,
    add_design_arguments,
    has_design_arguments,
    load_design,
    parse_design_arguments,
)
from benjamin.environment import CONTROL_PERIOD, HexapodEnvironment
from benjamin.gait import GaitRunner
from benjamin.model import build_model, reset_to_neutral_pose

TRACKING_CAMERA_DISTANCE = 0.6


def main() -> None:
    """Open the viewer in the mode chosen on the command line."""
    parser = argparse.ArgumentParser(
        description="View Benjamin with servo sliders, a gait, or a policy."
    )
    add_design_arguments(parser)
    driver = parser.add_mutually_exclusive_group()
    driver.add_argument(
        "--gait",
        action="store_true",
        help="walk the scripted gait and print how far each motion went",
    )
    driver.add_argument(
        "--policy",
        help="a policy.zip from train-benjamin, on its trained design",
        type=Path,
    )
    arguments = parser.parse_args()

    if arguments.policy is not None:
        if has_design_arguments(arguments):
            parser.error(
                "--policy uses its recorded design; omit the design argument"
            )
        play_policy(arguments.policy)
    elif arguments.gait:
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


def play_policy(policy_path: Path) -> None:
    """
    Play a trained policy in the viewer on its recorded design.

    Args:
        policy_path: A policy saved by `train-benjamin`.
    """
    design = load_design(policy_path.parent / DESIGN_FILE_NAME)
    agent = PPO.load(policy_path, device="cpu")
    environment = HexapodEnvironment(design.geometry)
    print(f"Playing {policy_path}.")
    print(f"It was trained on {design.describe()}.")
    print("Close the viewer to stop.")
    observation, _ = environment.reset()

    def step_policy() -> None:
        """Advance the policy by one control period, resetting after falls."""
        nonlocal observation
        action, _ = agent.predict(observation, deterministic=True)
        observation, _, terminated, truncated, _ = environment.step(action)
        if terminated or truncated:
            observation, _ = environment.reset()

    open_tracking_viewer(environment, step_policy)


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
