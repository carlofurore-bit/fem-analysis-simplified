"""Round-trip test for Project save/load."""

from pathlib import Path

import numpy as np

from femas.core.persistence import load, save
from femas.core.project import LoadCase, Part, Project


def test_round_trip(tmp_path: Path):
    proj = Project(name="zeobox")
    part = Part(name="Wall", source_path="C:/some/Wall.step", material_id="steel")
    proj.add_part(part)

    lc = LoadCase(name="lc1", part_id=part.id, analysis_kind="linear_static")
    proj.add_load_case(lc)

    proj.meshes["m1"] = {
        "nodes": np.random.rand(10, 3),
        "elements": np.arange(40, dtype=np.int32).reshape(4, 10),
    }
    proj.results[lc.id] = {
        "displacement": np.zeros((10, 3)),
        "von_mises_nodal": np.zeros(10),
    }

    out = tmp_path / "test.femas"
    save(proj, out)
    assert out.exists()

    loaded = load(out)
    assert loaded.name == "zeobox"
    assert part.id in loaded.parts
    assert loaded.parts[part.id].name == "Wall"
    assert lc.id in loaded.load_cases
    assert "m1" in loaded.meshes
    np.testing.assert_array_equal(loaded.meshes["m1"]["elements"].shape, (4, 10))
    assert lc.id in loaded.results
