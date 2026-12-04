from benjamin.geometry import MOTION_STROKES, HexapodGeometry
from benjamin.stroke_analysis import analyze_stroke


def test_forward_tripod_stroke_needs_bob_but_no_tilt() -> None:
    analysis = analyze_stroke(HexapodGeometry(), MOTION_STROKES["forward"])
    assert analysis.bob_max > 1e-4
    assert analysis.tilt_max < 1e-9
