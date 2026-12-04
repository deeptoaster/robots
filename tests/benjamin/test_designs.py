from pathlib import Path

from benjamin.designs import (
    DESIGN_GEOMETRIES,
    Design,
    load_design,
    save_design,
)


def test_saved_design_keeps_its_dimensions(tmp_path: Path) -> None:
    path = tmp_path / "design.json"
    design = Design(
        geometry=DESIGN_GEOMETRIES["outboard-knee"],
        name="outboard-knee",
    )
    save_design(design, path)
    assert load_design(path) == design
