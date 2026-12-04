"""Command-line training of a walking policy with PPO."""

import argparse
from datetime import datetime
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from benjamin.designs import (
    DESIGN_FILE_NAME,
    add_design_arguments,
    parse_design_arguments,
    save_design,
)
from benjamin.environment import HexapodEnvironment

ENVIRONMENT_COUNT = 8
POLICY_FILE_NAME = "policy.zip"
RUNS_DIRECTORY = Path("runs") / "benjamin"


def main() -> None:
    """Train a policy for the design on the command line and save it."""
    parser = argparse.ArgumentParser(
        description="Train a walking policy for one leg design with PPO."
    )
    add_design_arguments(parser)
    parser.add_argument("--timestep-count", default=5_000_000, type=int)
    arguments = parser.parse_args()
    design = parse_design_arguments(arguments)

    run_directory = RUNS_DIRECTORY / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    run_directory.mkdir(parents=True)
    save_design(design, run_directory / DESIGN_FILE_NAME)
    print(f"Training {design.describe()}.")
    print(f"Saving to {run_directory}.")
    environment = make_vec_env(
        HexapodEnvironment,
        env_kwargs={"geometry": design.geometry},
        n_envs=ENVIRONMENT_COUNT,
        vec_env_cls=SubprocVecEnv,
    )
    agent = PPO("MlpPolicy", environment, device="cpu", verbose=1)
    agent.learn(total_timesteps=arguments.timestep_count)
    agent.save(run_directory / POLICY_FILE_NAME)
    print(f"Saved {run_directory / POLICY_FILE_NAME}.")
