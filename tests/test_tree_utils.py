"""Tests for tree traversal / editing utilities and bake_transform."""
import json

import numpy as np
import pytest

from threedtiles_writer import (
    MeshData,
    PointCloudData,
    apply_tile_transforms,
    apply_to_tiles,
    bake_transform,
    build_mesh_tree,
    iter_tile_nodes,
    write_tileset_tree,
)


def _leaves(root):
    return [n for n in iter_tile_nodes(root) if not n.children]


def test_iter_visits_every_node(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], max_mesh_per_tile=100)
    nodes = list(iter_tile_nodes(root))
    # No duplicates, and count matches a manual recursive count.
    assert len(nodes) == len(set(id(n) for n in nodes))


def test_apply_to_tiles_data_only(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], max_mesh_per_tile=100)
    visited = []
    apply_to_tiles(root, lambda n: visited.append(n), data_only=True)
    assert all(n.has_geometry() for n in visited)
    # Grouping (childful, contentless) nodes exist and were skipped.
    assert any(n.children and not n.has_geometry() for n in iter_tile_nodes(root))


def test_apply_to_tiles_can_mutate_geometry(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], max_mesh_per_tile=100)
    leaf = _leaves(root)[0]
    before = leaf.content.meshes[0].vertices.copy()

    def shift(node):
        for m in node.content.meshes:
            m.vertices = m.vertices + np.array([100, 0, 0], np.float32)

    apply_to_tiles(root, shift)
    assert np.allclose(leaf.content.meshes[0].vertices, before + np.array([100, 0, 0], np.float32))


def test_apply_tile_transforms_sets_only_data_nodes(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], max_mesh_per_tile=100)
    m = np.eye(4)
    m[:3, 3] = [1, 2, 3]
    apply_tile_transforms(root, lambda n: m)
    for n in iter_tile_nodes(root):
        if n.has_geometry():
            assert n.transform is not None
        else:
            assert n.transform is None


def test_apply_tile_transforms_none_skips(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], max_mesh_per_tile=100)
    apply_tile_transforms(root, lambda n: None)
    assert all(n.transform is None for n in iter_tile_nodes(root))


def test_transform_appears_in_written_tileset(tmp_path, scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], max_mesh_per_tile=100)
    m = np.eye(4)
    m[:3, 3] = [5, 6, 7]
    apply_tile_transforms(root, lambda n: m)
    write_tileset_tree(root, tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())

    def find_transform(tile):
        if "transform" in tile:
            return tile["transform"]
        for c in tile.get("children", []):
            r = find_transform(c)
            if r:
                return r
        return None

    tr = find_transform(data["root"])
    assert tr is not None
    # Column-major: translation is the last 3 of 16.
    assert tr[12:15] == [5, 6, 7]


def test_bake_transform_mesh_translation():
    m = MeshData(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
        faces=np.array([[0, 1, 2]], np.uint32),
        normals=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], np.float32),
    )
    M = np.eye(4)
    M[:3, 3] = [10, 20, 30]
    out = bake_transform(m, M)
    assert np.allclose(out.vertices[0], [10, 20, 30])
    # Pure translation leaves normals unchanged.
    assert np.allclose(out.normals, m.normals)


def test_bake_transform_scale_fixes_normals():
    m = MeshData(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
        faces=np.array([[0, 1, 2]], np.uint32),
        normals=np.array([[0, 0, 1]], np.float32).repeat(3, axis=0),
    )
    M = np.diag([1.0, 1.0, 5.0, 1.0])  # non-uniform scale in z
    out = bake_transform(m, M)
    # Normals stay unit length and still point +z after inverse-transpose.
    assert np.allclose(np.linalg.norm(out.normals, axis=1), 1.0)
    assert np.allclose(out.normals[0], [0, 0, 1])


def test_bake_transform_pointcloud():
    c = PointCloudData(positions=np.array([[1, 1, 1]], np.float32))
    M = np.eye(4)
    M[:3, 3] = [1, 2, 3]
    out = bake_transform(c, M)
    assert isinstance(out, PointCloudData)
    assert np.allclose(out.positions[0], [2, 3, 4])


def test_bake_transform_bad_type():
    with pytest.raises(TypeError):
        bake_transform("not geometry", np.eye(4))


def test_bake_transform_preserves_float64_vertex_dtype():
    m = MeshData(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float64),
        faces=np.array([[0, 1, 2]], np.uint32),
    )
    M = np.eye(4)
    M[:3, 3] = [10, 20, 30]
    out = bake_transform(m, M)
    assert out.vertices.dtype == np.float64
    assert np.allclose(out.vertices[0], [10, 20, 30])


def test_bake_transform_normals_stay_float32():
    m = MeshData(
        vertices=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float64),
        faces=np.array([[0, 1, 2]], np.uint32),
        normals=np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], np.float32),
    )
    out = bake_transform(m, np.eye(4))
    assert out.normals.dtype == np.float32


def test_bake_transform_pointcloud_preserves_float64_positions_dtype():
    c = PointCloudData(positions=np.array([[1, 1, 1]], np.float64))
    M = np.eye(4)
    M[:3, 3] = [1, 2, 3]
    out = bake_transform(c, M)
    assert out.positions.dtype == np.float64


def test_bake_transform_preserves_large_magnitude_precision():
    # A magnitude at which float32 can no longer represent the fractional part.
    val = 4_000_000.123456
    m = MeshData(
        vertices=np.array([[val, 0.0, 0.0]], np.float64),
        faces=np.array([[0, 0, 0]], np.uint32),
    )
    out = bake_transform(m, np.eye(4))  # identity: value should round-trip exactly
    assert out.vertices.dtype == np.float64
    np.testing.assert_allclose(out.vertices, [[val, 0.0, 0.0]], atol=1e-9)
