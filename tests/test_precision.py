"""Tests for the float32 precision-loss warning (`to_float32_checked`) and its
wiring through the mesh / point-cloud writers.

Magnitude used to force a detectable precision loss: casting
4_000_000.123456 to float32 loses ~0.123 m (float32's ~7 significant digits
at that magnitude), comfortably above the 1 mm default threshold.
"""
import numpy as np
import pytest

from threedtiles_writer import (
    MeshData,
    PointCloudData,
    TileNode,
    write_mesh_tiled,
    write_pointcloud_tiled,
    write_pointcloud_v1_0,
    write_pointcloud_v1_1,
    write_tileset_tree,
    write_tileset_v1_0,
    write_tileset_v1_1,
)
from threedtiles_writer.tiling import to_float32_checked

_LARGE_OFFSET = np.array([4_000_000.123456, 0.0, 0.0])


def _shifted_tetra(offset: np.ndarray | None = None) -> MeshData:
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.5, 1]], dtype=np.float64
    )
    if offset is not None:
        v = v + offset
    f = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.uint32)
    return MeshData(vertices=v, faces=f)


def _shifted_cloud(offset: np.ndarray | None = None) -> PointCloudData:
    rng = np.random.default_rng(0)
    pts = rng.random((50, 3)).astype(np.float64)
    if offset is not None:
        pts = pts + offset
    return PointCloudData(positions=pts)


def _has_precision_warning(records) -> bool:
    return any("precision" in str(r.message).lower() for r in records)


# ---------------------------------------------------------------------------
# to_float32_checked (unit level)
# ---------------------------------------------------------------------------


def test_to_float32_checked_warns_on_large_magnitude():
    coords = np.array([[4_000_000.123456, 0.0, 0.0]], dtype=np.float64)
    with pytest.warns(UserWarning, match="precision"):
        result = to_float32_checked(coords, "test-tile")
    assert result.dtype == np.float32


def test_to_float32_checked_no_warning_for_small_coordinates(recwarn):
    coords = np.array([[1.234567, -2.345678, 0.5]], dtype=np.float64)
    to_float32_checked(coords, "test-tile")
    assert not _has_precision_warning(recwarn)


def test_to_float32_checked_threshold_none_disables_check(recwarn):
    coords = np.array([[4_000_000.123456, 0.0, 0.0]], dtype=np.float64)
    to_float32_checked(coords, "test-tile", threshold=None)
    assert not _has_precision_warning(recwarn)


def test_to_float32_checked_looser_custom_threshold_suppresses_warning(recwarn):
    coords = np.array([[4_000_000.123456, 0.0, 0.0]], dtype=np.float64)
    # Round-trip error here is ~0.123 m; a 1 m threshold should not fire.
    to_float32_checked(coords, "test-tile", threshold=1.0)
    assert not _has_precision_warning(recwarn)


def test_to_float32_checked_tighter_custom_threshold_still_warns():
    coords = np.array([[100.0001234, 0.0, 0.0]], dtype=np.float64)
    # Round-trip error here is ~1.3e-6 m; well below the 1 mm default, but a
    # sub-nanometre threshold should still flag it.
    with pytest.warns(UserWarning, match="precision"):
        to_float32_checked(coords, "test-tile", threshold=1e-9)


def test_to_float32_checked_returns_float32_dtype():
    coords = np.zeros((3, 3), dtype=np.float64)
    result = to_float32_checked(coords, "label")
    assert result.dtype == np.float32


def test_to_float32_checked_warning_message_includes_label():
    coords = np.array([[4_000_000.123456, 0.0, 0.0]], dtype=np.float64)
    with pytest.warns(UserWarning, match="my_tile_label"):
        to_float32_checked(coords, "my_tile_label")


def test_to_float32_checked_empty_array_no_error(recwarn):
    coords = np.zeros((0, 3), dtype=np.float64)
    result = to_float32_checked(coords, "label")
    assert result.shape == (0, 3)
    assert result.dtype == np.float32
    assert not _has_precision_warning(recwarn)


# ---------------------------------------------------------------------------
# Mesh writers: warning fires end-to-end for un-recentered geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("writer", [write_tileset_v1_0, write_tileset_v1_1])
def test_mesh_writer_warns_on_unrecentered_vertices(tmp_path, writer):
    mesh = _shifted_tetra(_LARGE_OFFSET)
    with pytest.warns(UserWarning, match="precision"):
        writer(mesh, tmp_path / "out", overwrite=True)


@pytest.mark.parametrize("writer", [write_tileset_v1_0, write_tileset_v1_1])
def test_mesh_writer_no_warning_for_recentered_vertices(tmp_path, writer, recwarn):
    mesh = _shifted_tetra()
    writer(mesh, tmp_path / "out", overwrite=True)
    assert not _has_precision_warning(recwarn)


@pytest.mark.parametrize("writer", [write_tileset_v1_0, write_tileset_v1_1])
def test_mesh_writer_threshold_none_disables_warning(tmp_path, writer, recwarn):
    mesh = _shifted_tetra(_LARGE_OFFSET)
    writer(mesh, tmp_path / "out", overwrite=True, precision_warning_threshold_m=None)
    assert not _has_precision_warning(recwarn)


# ---------------------------------------------------------------------------
# Point-cloud writers: same coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("writer", [write_pointcloud_v1_0, write_pointcloud_v1_1])
def test_pointcloud_writer_warns_on_unrecentered_positions(tmp_path, writer):
    cloud = _shifted_cloud(_LARGE_OFFSET)
    with pytest.warns(UserWarning, match="precision"):
        writer(cloud, tmp_path / "out", overwrite=True)


@pytest.mark.parametrize("writer", [write_pointcloud_v1_0, write_pointcloud_v1_1])
def test_pointcloud_writer_no_warning_for_recentered_positions(tmp_path, writer, recwarn):
    cloud = _shifted_cloud()
    writer(cloud, tmp_path / "out", overwrite=True)
    assert not _has_precision_warning(recwarn)


@pytest.mark.parametrize("writer", [write_pointcloud_v1_0, write_pointcloud_v1_1])
def test_pointcloud_writer_threshold_none_disables_warning(tmp_path, writer, recwarn):
    cloud = _shifted_cloud(_LARGE_OFFSET)
    writer(cloud, tmp_path / "out", overwrite=True, precision_warning_threshold_m=None)
    assert not _has_precision_warning(recwarn)


# ---------------------------------------------------------------------------
# write_tileset_tree / write_mesh_tiled / write_pointcloud_tiled forwarding
# ---------------------------------------------------------------------------


def test_write_tileset_tree_warns_on_unrecentered_leaf(tmp_path):
    leaf = TileNode.mesh(geometric_error=0.0, meshes=_shifted_tetra(_LARGE_OFFSET))
    root = TileNode(geometric_error=10.0, children={"leaf": leaf})
    with pytest.warns(UserWarning, match="precision"):
        write_tileset_tree(root, tmp_path / "tree", version="1.1", overwrite=True)


def test_write_tileset_tree_threshold_none_disables_warning(tmp_path, recwarn):
    leaf = TileNode.mesh(geometric_error=0.0, meshes=_shifted_tetra(_LARGE_OFFSET))
    root = TileNode(geometric_error=10.0, children={"leaf": leaf})
    write_tileset_tree(
        root,
        tmp_path / "tree",
        version="1.1",
        overwrite=True,
        precision_warning_threshold_m=None,
    )
    assert not _has_precision_warning(recwarn)


def test_write_mesh_tiled_forwards_precision_threshold(tmp_path):
    meshes = [_shifted_tetra(_LARGE_OFFSET)]
    with pytest.warns(UserWarning, match="precision"):
        write_mesh_tiled(meshes, tmp_path / "tiled", max_mesh_per_tile=10, overwrite=True)


def test_write_mesh_tiled_threshold_none_disables_warning(tmp_path, recwarn):
    meshes = [_shifted_tetra(_LARGE_OFFSET)]
    write_mesh_tiled(
        meshes,
        tmp_path / "tiled",
        max_mesh_per_tile=10,
        overwrite=True,
        precision_warning_threshold_m=None,
    )
    assert not _has_precision_warning(recwarn)


def test_write_pointcloud_tiled_forwards_precision_threshold(tmp_path):
    cloud = _shifted_cloud(_LARGE_OFFSET)
    with pytest.warns(UserWarning, match="precision"):
        write_pointcloud_tiled(cloud, tmp_path / "tiled", max_points_per_tile=1000, overwrite=True)


def test_write_pointcloud_tiled_threshold_none_disables_warning(tmp_path, recwarn):
    cloud = _shifted_cloud(_LARGE_OFFSET)
    write_pointcloud_tiled(
        cloud,
        tmp_path / "tiled",
        max_points_per_tile=1000,
        overwrite=True,
        precision_warning_threshold_m=None,
    )
    assert not _has_precision_warning(recwarn)
