import mujoco

from benjamin.geometry import HexapodGeometry
from benjamin.model import build_model, reset_to_neutral_pose


def test_servos_hold_neutral_pose() -> None:
    model = build_model(HexapodGeometry())
    data = mujoco.MjData(model)
    reset_to_neutral_pose(model, data)
    start_height = float(data.qpos[2])
    while data.time < 1.0:
        mujoco.mj_step(model, data)
    assert abs(float(data.qpos[2]) - start_height) < 0.005
