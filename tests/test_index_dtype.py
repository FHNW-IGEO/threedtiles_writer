"""16-bit glTF indices for small tiles (CesiumGS/cesium#13815 workaround)."""
import struct

import numpy as np
import pygltflib
import pytest

from threedtiles_writer import MeshData, write_tileset_v1_0, write_tileset_v1_1
from threedtiles_writer.tiling import index_dtype

UNSIGNED_SHORT = 5123
UNSIGNED_INT = 5125
_COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}


def _grid_mesh(n_tris: int, n_verts: int | None = None) -> MeshData:
    """A mesh with ``n_tris`` triangles over ``n_verts`` vertices (default: 3 per triangle)."""
    n_verts = n_verts if n_verts is not None else 3 * n_tris
    rng = np.random.default_rng(0)
    vertices = rng.random((n_verts, 3)).astype(np.float32)
    faces = (np.arange(3 * n_tris, dtype=np.uint32) % n_verts).reshape(n_tris, 3)
    return MeshData(vertices=vertices, faces=faces)


def _load_glb(tmp_path) -> pygltflib.GLTF2:
    return pygltflib.GLTF2().load(str(next((tmp_path / "tiles").glob("*.glb"))))


def _load_b3dm(tmp_path) -> pygltflib.GLTF2:
    b3dm = next((tmp_path / "tiles").glob("*.b3dm")).read_bytes()
    h = struct.unpack_from("<6I", b3dm, 4)
    offset = 28 + sum(h[2:])
    glb_path = tmp_path / "_extracted.glb"
    glb_path.write_bytes(b3dm[offset:])
    return pygltflib.GLTF2().load(str(glb_path))


def _index_accessors(gltf: pygltflib.GLTF2) -> list[pygltflib.Accessor]:
    return [gltf.accessors[p.indices] for p in gltf.meshes[0].primitives]


def _read_indices(gltf: pygltflib.GLTF2, accessor: pygltflib.Accessor) -> np.ndarray:
    bv = gltf.bufferViews[accessor.bufferView]
    dtype = np.uint16 if accessor.componentType == UNSIGNED_SHORT else np.uint32
    blob = bytes(gltf.binary_blob())
    raw = blob[bv.byteOffset: bv.byteOffset + bv.byteLength]
    return np.frombuffer(raw, dtype=dtype).reshape(-1, 3)


def _assert_aligned(gltf: pygltflib.GLTF2) -> None:
    for acc in gltf.accessors:
        bv = gltf.bufferViews[acc.bufferView]
        size = _COMPONENT_SIZE[acc.componentType]
        assert ((bv.byteOffset or 0) + (acc.byteOffset or 0)) % size == 0


@pytest.mark.parametrize(
    ("n_vertices", "expected"),
    [(1, np.uint16), (65_534, np.uint16), (65_535, np.uint32), (200_000, np.uint32)],
)
def test_index_dtype_threshold(n_vertices, expected):
    assert index_dtype(n_vertices) is expected


def test_small_tile_uses_uint16_v11(tmp_path, two_boxes):
    write_tileset_v1_1(two_boxes, tmp_path, overwrite=True)
    gltf = _load_glb(tmp_path)
    assert all(a.componentType == UNSIGNED_SHORT for a in _index_accessors(gltf))
    _assert_aligned(gltf)


def test_small_tile_uses_uint16_v10(tmp_path, two_boxes):
    write_tileset_v1_0(two_boxes, tmp_path, overwrite=True)
    gltf = _load_b3dm(tmp_path)
    assert all(a.componentType == UNSIGNED_SHORT for a in _index_accessors(gltf))
    _assert_aligned(gltf)


def test_large_tile_keeps_uint32_v11(tmp_path):
    write_tileset_v1_1(_grid_mesh(30_000, 65_535), tmp_path, overwrite=True)
    gltf = _load_glb(tmp_path)
    assert all(a.componentType == UNSIGNED_INT for a in _index_accessors(gltf))


def test_large_tile_keeps_uint32_v10(tmp_path):
    write_tileset_v1_0(_grid_mesh(30_000, 65_535), tmp_path, overwrite=True)
    gltf = _load_b3dm(tmp_path)
    assert all(a.componentType == UNSIGNED_INT for a in _index_accessors(gltf))


def test_odd_triangle_count_round_trip_v11(tmp_path):
    meshes = [_grid_mesh(3), _grid_mesh(5)]  # odd counts -> 2-byte tail per view
    write_tileset_v1_1(
        meshes, tmp_path, attributes={"height": np.array([1.0, 2.0], np.float32)},
        overwrite=True,
    )
    gltf = _load_glb(tmp_path)
    accs = _index_accessors(gltf)
    assert [a.componentType for a in accs] == [UNSIGNED_SHORT] * 2
    # Faces are rebased per mesh by concat_meshes: mesh 2 starts after mesh 1's vertices.
    np.testing.assert_array_equal(_read_indices(gltf, accs[0]), meshes[0].faces)
    np.testing.assert_array_equal(_read_indices(gltf, accs[1]), meshes[1].faces + 9)
    _assert_aligned(gltf)


def test_odd_triangle_count_alignment_v10(tmp_path):
    meshes = [_grid_mesh(3), _grid_mesh(5)]
    write_tileset_v1_0(
        meshes, tmp_path, attributes={"height": np.array([1.0, 2.0], np.float32)},
        overwrite=True,
    )
    gltf = _load_b3dm(tmp_path)
    accs = _index_accessors(gltf)
    np.testing.assert_array_equal(_read_indices(gltf, accs[0]), meshes[0].faces)
    np.testing.assert_array_equal(_read_indices(gltf, accs[1]), meshes[1].faces + 9)
    _assert_aligned(gltf)


def test_feature_ids_still_present_after_uint16(tmp_path, two_boxes, sample_attributes):
    write_tileset_v1_1(two_boxes, tmp_path, attributes=sample_attributes, overwrite=True)
    gltf = _load_glb(tmp_path)
    assert "EXT_mesh_features" in (gltf.extensionsUsed or [])
    assert hasattr(gltf.meshes[0].primitives[0].attributes, "_FEATURE_ID_0")
    _assert_aligned(gltf)
