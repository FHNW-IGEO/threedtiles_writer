"""End-to-end tests for 3D Tiles 1.1 writer."""
import json
import struct
from pathlib import Path

import numpy as np
import pygltflib
import pytest

from threedtiles_writer import write_tileset_v1_1


def test_single_tile_creates_files(tmp_path, simple_tetrahedron):
    write_tileset_v1_1(simple_tetrahedron, tmp_path, overwrite=True)
    assert (tmp_path / "tileset.json").exists()
    glb_files = list((tmp_path / "tiles").glob("*.glb"))
    assert len(glb_files) == 1


def test_tileset_json_version_1_1(tmp_path, simple_tetrahedron):
    write_tileset_v1_1(simple_tetrahedron, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == "1.1"


def test_content_uri_is_glb(tmp_path, simple_tetrahedron):
    write_tileset_v1_1(simple_tetrahedron, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    uri = data["root"]["content"]["uri"]
    assert uri.endswith(".glb")


def test_glb_is_valid_gltf(tmp_path, simple_tetrahedron):
    write_tileset_v1_1(simple_tetrahedron, tmp_path, overwrite=True)
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))
    assert gltf.meshes, "GLB should contain at least one mesh"


def test_multi_mesh_single_tile(tmp_path, two_boxes):
    write_tileset_v1_1(two_boxes, tmp_path, overwrite=True)
    glb_files = list((tmp_path / "tiles").glob("*.glb"))
    # All meshes go into one tile
    assert len(glb_files) == 1


def test_metadata_extensions_present(tmp_path, two_boxes, sample_attributes):
    write_tileset_v1_1(two_boxes, tmp_path, attributes=sample_attributes, overwrite=True)
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))

    assert "EXT_mesh_features" in (gltf.extensionsUsed or [])
    assert "EXT_structural_metadata" in (gltf.extensionsUsed or [])


def test_metadata_feature_id_attribute(tmp_path, two_boxes, sample_attributes):
    write_tileset_v1_1(two_boxes, tmp_path, attributes=sample_attributes, overwrite=True)
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))

    primitive = gltf.meshes[0].primitives[0]
    assert hasattr(primitive.attributes, "_FEATURE_ID_0"), (
        "Primitive must have _FEATURE_ID_0 attribute"
    )


def test_metadata_schema_has_properties(tmp_path, two_boxes, sample_attributes):
    write_tileset_v1_1(two_boxes, tmp_path, attributes=sample_attributes, overwrite=True)
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))

    ext = gltf.extensions["EXT_structural_metadata"]
    schema_classes = ext["schema"]["classes"]
    props = next(iter(schema_classes.values()))["properties"]
    # height and floors should appear (numeric); name is a string
    assert "height" in props
    assert "floors" in props
    assert "name" in props


def test_numeric_property_values_round_trip(tmp_path, two_boxes):
    """Verify float32 heights are recovered from the property table buffer view."""
    heights = np.array([10.0, 20.0], dtype=np.float32)
    write_tileset_v1_1(
        two_boxes, tmp_path, attributes={"height": heights}, overwrite=True
    )
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))

    ext = gltf.extensions["EXT_structural_metadata"]
    pt = ext["propertyTables"][0]
    bv_idx = pt["properties"]["height"]["values"]
    bv = gltf.bufferViews[bv_idx]
    blob = bytes(gltf.binary_blob())
    raw = blob[bv.byteOffset: bv.byteOffset + bv.byteLength]
    recovered = np.frombuffer(raw, dtype=np.float32)
    np.testing.assert_allclose(recovered, heights, rtol=1e-5)


def test_string_property_round_trip(tmp_path, two_boxes):
    names = ["building_A", "building_B"]
    write_tileset_v1_1(two_boxes, tmp_path, attributes={"name": names}, overwrite=True)
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))

    ext = gltf.extensions["EXT_structural_metadata"]
    pt = ext["propertyTables"][0]
    col = pt["properties"]["name"]
    blob = bytes(gltf.binary_blob())

    off_bv = gltf.bufferViews[col["stringOffsets"]]
    offsets = np.frombuffer(
        blob[off_bv.byteOffset: off_bv.byteOffset + off_bv.byteLength],
        dtype=np.uint32,
    )
    data_bv = gltf.bufferViews[col["values"]]
    data = blob[data_bv.byteOffset: data_bv.byteOffset + data_bv.byteLength]

    recovered = [
        data[offsets[i]: offsets[i + 1]].decode("utf-8")
        for i in range(len(offsets) - 1)
    ]
    assert recovered == names


def test_no_data_round_trip(tmp_path, two_boxes):
    """An int column with a declared sentinel keeps its INT componentType and
    gets a matching `noData` schema entry, instead of promoting to float."""
    sentinel = np.iinfo(np.int64).min
    ids = np.array([42, sentinel], dtype=np.int64)
    write_tileset_v1_1(
        two_boxes,
        tmp_path,
        attributes={"egid": ids},
        no_data={"egid": int(sentinel)},
        overwrite=True,
    )
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))

    ext = gltf.extensions["EXT_structural_metadata"]
    schema_classes = ext["schema"]["classes"]
    prop = next(iter(schema_classes.values()))["properties"]["egid"]
    assert prop["componentType"] == "INT64"
    assert prop["noData"] == int(sentinel)

    pt = ext["propertyTables"][0]
    bv_idx = pt["properties"]["egid"]["values"]
    bv = gltf.bufferViews[bv_idx]
    blob = bytes(gltf.binary_blob())
    raw = blob[bv.byteOffset: bv.byteOffset + bv.byteLength]
    recovered = np.frombuffer(raw, dtype=np.int64)
    np.testing.assert_array_equal(recovered, ids)


def test_with_transform(tmp_path, simple_tetrahedron):
    from threedtiles_writer import ecef_transform
    T = ecef_transform(8.55, 47.37)
    write_tileset_v1_1(simple_tetrahedron, tmp_path, transform=T, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert "transform" in data["root"]
    written = data["root"]["transform"]
    assert len(written) == 16
    np.testing.assert_allclose(written, T.flatten("F"), rtol=1e-6)
