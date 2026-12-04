from gymnasium.utils.env_checker import check_env

from benjamin.environment import HexapodEnvironment


def test_environment_passes_gymnasium_checks() -> None:
    check_env(HexapodEnvironment(), skip_render_check=True)
