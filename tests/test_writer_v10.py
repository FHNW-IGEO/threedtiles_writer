"""End-to-end tests for 3D Tiles 1.0 writer."""
import json
import struct
from pathlib import Path

import numpy as np
import pygltflib
import pytest

from threedtiles_writer import (
    write_pointcloud_v1_0,
    write_pointcloud_v1_1,
    write_tileset_v1_0,
    write_tileset_v1_1,
)


# ---------------------------------------------------------------------------
# B3DM binary parsing helpers
# ---------------------------------------------------------------------------

def _b3dm_header(data: bytes) -> dict:
    """Parse the 28-byte B3DM header."""
    magic = data[:4]
    version, byte_len, ft_json_len, ft_bin_len, bt_json_len, bt_bin_len = struct.unpack_from("<6I", data, 4)
    return dict(
        magic=magic,
        version=version,
        byte_length=byte_len,
        ft_json_len=ft_json_len,
        ft_bin_len=ft_bin_len,
        bt_json_len=bt_json_len,
        bt_bin_len=bt_bin_len,
    )


def _glb_bytes(b3dm: bytes) -> bytes:
    """Extract the embedded GLB payload from a B3DM byte string."""
    h = _b3dm_header(b3dm)
    offset = 28 + h["ft_json_len"] + h["ft_bin_len"] + h["bt_json_len"] + h["bt_bin_len"]
    return b3dm[offset:]


def _load_gltf(b3dm: bytes, tmp_path: Path) -> pygltflib.GLTF2:
    """Write the embedded GLB to a temp file and load it with pygltflib."""
    glb_path = tmp_path / "_extracted.glb"
    glb_path.write_bytes(_glb_bytes(b3dm))
    return pygltflib.GLTF2().load(str(glb_path))


def _parse_batch_table(b3dm: bytes) -> tuple[dict, bytes]:
    """Return (batch_table_json_dict, binary_data_bytes) from a B3DM."""
    h = _b3dm_header(b3dm)
    if h["bt_json_len"] == 0:
        return {}, b""
    bt_start = 28 + h["ft_json_len"] + h["ft_bin_len"]
    bt_section = b3dm[bt_start : bt_start + h["bt_json_len"]]
    bt_dict, json_end = json.JSONDecoder().raw_decode(bt_section.decode("latin-1"))
    bin_start = (json_end + 7) & ~7
    return bt_dict, bt_section[bin_start:]


def test_single_tile_creates_files(tmp_path, simple_tetrahedron):
    ts = write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)

    assert (tmp_path / "tileset.json").exists()
    b3dm_files = list((tmp_path / "tiles").glob("*.b3dm"))
    assert len(b3dm_files) == 1


def test_tileset_json_version(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == "1.0"


def test_tileset_json_has_geometric_error(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, geometric_error=50.0, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["geometricError"] == pytest.approx(50.0)


def test_tileset_json_has_content_uri(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    root = data["root"]
    assert "content" in root
    assert root["content"]["uri"].endswith(".b3dm")


def test_multi_mesh_single_tile(tmp_path, two_boxes):
    write_tileset_v1_0(two_boxes, tmp_path, overwrite=True)
    b3dm_files = list((tmp_path / "tiles").glob("*.b3dm"))
    # All meshes go into one tile
    assert len(b3dm_files) == 1


def test_with_numeric_attributes(tmp_path, two_boxes, sample_attributes):
    write_tileset_v1_0(two_boxes, tmp_path, attributes=sample_attributes, overwrite=True)
    # Verify the tileset.json was written; actual batch-table parsing is a deeper round-trip
    assert (tmp_path / "tileset.json").exists()
    b3dm_files = list((tmp_path / "tiles").glob("*.b3dm"))
    assert len(b3dm_files) == 1


def test_with_transform(tmp_path, simple_tetrahedron):
    from threedtiles_writer import ecef_transform
    T = ecef_transform(8.55, 47.37)
    write_tileset_v1_0(simple_tetrahedron, tmp_path, transform=T, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert "transform" in data["root"]
    written = data["root"]["transform"]
    assert len(written) == 16
    np.testing.assert_allclose(written, T.flatten("F"), rtol=1e-6)


@pytest.mark.parametrize("refine", ["ADD", "REPLACE"])
@pytest.mark.parametrize(
    ("writer", "fixture"),
    [
        (write_tileset_v1_0, "simple_tetrahedron"),
        (write_tileset_v1_1, "simple_tetrahedron"),
        (write_pointcloud_v1_0, "simple_cloud"),
        (write_pointcloud_v1_1, "simple_cloud"),
    ],
)
def test_refine_is_written(tmp_path, request, writer, fixture, refine):
    """The ``refine`` argument must reach the root tile for every writer."""
    writer(request.getfixturevalue(fixture), tmp_path, refine=refine, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["root"]["refine"] == refine


# ---------------------------------------------------------------------------
# B3DM binary correctness
# ---------------------------------------------------------------------------

def test_b3dm_header_magic_and_version(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    h = _b3dm_header(b3dm)
    assert h["magic"] == b"b3dm"
    assert h["version"] == 1


def test_b3dm_bytelength_matches_file_size(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    assert _b3dm_header(b3dm)["byte_length"] == len(b3dm)


def test_b3dm_embedded_glb_magic_and_version(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    glb = _glb_bytes(b3dm)
    assert glb[:4] == b"glTF", "Embedded payload must start with GLB magic"
    assert struct.unpack_from("<I", glb, 4)[0] == 2, "Embedded GLB must be version 2"


def test_b3dm_embedded_gltf_has_mesh(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    gltf = _load_gltf(b3dm, tmp_path)
    assert gltf.meshes, "Embedded GLB must contain at least one mesh"


def test_b3dm_vertex_count_matches_input(tmp_path, simple_tetrahedron):
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    gltf = _load_gltf(b3dm, tmp_path)
    acc = gltf.accessors[gltf.meshes[0].primitives[0].attributes.POSITION]
    assert acc.count == len(simple_tetrahedron.vertices)


def test_b3dm_vertex_positions_rotated_to_yup(tmp_path, simple_tetrahedron):
    """Vertices in the GLB must be in y-up; rotating back must recover the original z-up input."""
    write_tileset_v1_0(simple_tetrahedron, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    gltf = _load_gltf(b3dm, tmp_path)
    acc = gltf.accessors[gltf.meshes[0].primitives[0].attributes.POSITION]
    bv = gltf.bufferViews[acc.bufferView]
    blob = bytes(gltf.binary_blob())
    verts_yup = np.frombuffer(blob[bv.byteOffset : bv.byteOffset + bv.byteLength], dtype=np.float32).reshape(-1, 3)
    # Inverse of _R_ZUP_TO_YUP (x'=x, y'=z, z'=-y): x=x', y=-z', z=y'
    verts_zup = np.column_stack([verts_yup[:, 0], -verts_yup[:, 2], verts_yup[:, 1]])
    np.testing.assert_allclose(verts_zup, simple_tetrahedron.vertices, atol=1e-5)


def test_b3dm_has_batchid_attribute(tmp_path, two_boxes):
    write_tileset_v1_0(two_boxes, tmp_path, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    gltf = _load_gltf(b3dm, tmp_path)
    prim = gltf.meshes[0].primitives[0]
    assert getattr(prim.attributes, "_BATCHID", None) is not None, (
        "Primitive must have _BATCHID for batch table support"
    )


def test_b3dm_float_batch_table_round_trip(tmp_path, two_boxes):
    heights = np.array([10.0, 20.0], dtype=np.float32)
    write_tileset_v1_0(two_boxes, tmp_path, attributes={"height": heights}, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    bt, bin_data = _parse_batch_table(b3dm)
    assert "height" in bt, "Batch table must contain 'height'"
    prop = bt["height"]
    assert prop["type"] == "SCALAR"
    byte_off = prop["byteOffset"]
    recovered = np.frombuffer(bin_data[byte_off : byte_off + heights.nbytes], dtype=np.float32)
    np.testing.assert_allclose(recovered, heights, rtol=1e-5)


def test_b3dm_int_batch_table_round_trip(tmp_path, two_boxes):
    floors = np.array([3, 5], dtype=np.int32)
    write_tileset_v1_0(two_boxes, tmp_path, attributes={"floors": floors}, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    bt, bin_data = _parse_batch_table(b3dm)
    assert "floors" in bt
    prop = bt["floors"]
    byte_off = prop["byteOffset"]
    recovered = np.frombuffer(bin_data[byte_off : byte_off + floors.nbytes], dtype=np.int32)
    np.testing.assert_array_equal(recovered, floors)


def test_b3dm_string_attribute_in_batch_table_json(tmp_path, two_boxes):
    names = ["building_A", "building_B"]
    write_tileset_v1_0(two_boxes, tmp_path, attributes={"name": names}, overwrite=True)
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    bt, _ = _parse_batch_table(b3dm)
    assert bt.get("name") == names
