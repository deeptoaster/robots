import mujoco

from benjamin.designs import DESIGN_GEOMETRIES
from benjamin.model import build_model, reset_to_neutral_pose


def test_servos_hold_neutral_pose() -> None:
    for geometry in DESIGN_GEOMETRIES.values():
        model = build_model(geometry)
        data = mujoco.MjData(model)
        reset_to_neutral_pose(model, data)
        start_height = float(data.qpos[2])
        while data.time < 1.0:
            mujoco.mj_step(model, data)
        assert abs(float(data.qpos[2]) - start_height) < 0.005
