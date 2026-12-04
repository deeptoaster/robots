from benjamin.designs import DESIGN_GEOMETRIES
from benjamin.environment import HexapodEnvironment
from benjamin.gait import MOTION_DURATION, run_gait


def test_scripted_gait_walks_forward() -> None:
    environment = HexapodEnvironment(DESIGN_GEOMETRIES["outboard-knee"])
    run_gait(environment, MOTION_DURATION)
    x, _, _ = environment.planar_pose
    assert x > 0.15
