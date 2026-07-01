"""End-to-end tests for the 3D Tiles 1.1 glTF POINTS point-cloud writer."""
import json

import numpy as np
import pygltflib

from threedtiles_writer import write_pointcloud_v1_1


def test_creates_glb(tmp_path, simple_cloud):
    write_pointcloud_v1_1(simple_cloud, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == "1.1"
    assert data["root"]["content"]["uri"].endswith(".glb")


def test_primitive_is_points_mode(tmp_path, simple_cloud):
    write_pointcloud_v1_1(simple_cloud, tmp_path, overwrite=True)
    glb = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb))
    prim = gltf.meshes[0].primitives[0]
    assert prim.mode == pygltflib.POINTS
    assert prim.indices is None
    assert prim.attributes.POSITION is not None
    assert prim.attributes.COLOR_0 is not None


def test_position_accessor_has_min_max(tmp_path, simple_cloud):
    write_pointcloud_v1_1(simple_cloud, tmp_path, overwrite=True)
    glb = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb))
    pos = gltf.accessors[gltf.meshes[0].primitives[0].attributes.POSITION]
    assert pos.min is not None and pos.max is not None
    assert pos.count == len(simple_cloud)


def test_metadata_extensions_present(tmp_path, two_clouds):
    attrs = {"label": ["a", "b"], "height": np.array([1.0, 2.0], np.float32)}
    write_pointcloud_v1_1(two_clouds, tmp_path, attributes=attrs, overwrite=True)
    glb = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb))
    assert "EXT_mesh_features" in gltf.extensionsUsed
    assert "EXT_structural_metadata" in gltf.extensionsUsed
    prim = gltf.meshes[0].primitives[0]
    assert getattr(prim.attributes, "_FEATURE_ID_0") is not None


def test_no_colors_ok(tmp_path):
    pts = np.random.rand(40, 3).astype(np.float32)
    write_pointcloud_v1_1(pts, tmp_path, overwrite=True)
    glb = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb))
    assert gltf.meshes[0].primitives[0].attributes.COLOR_0 is None
