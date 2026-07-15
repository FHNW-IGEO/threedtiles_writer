"""Tests for the point-cloud octree tiler."""
import json

import numpy as np

from threedtiles_writer import build_pointcloud_octree, write_pointcloud_tiled


def _walk(node):
    """Yield every node in the tree."""
    yield node
    for child in node.children.values():
        yield from _walk(child)


def _total_points(root):
    return sum(
        len(n.content.pointclouds.positions)
        for n in _walk(root)
        if n.content is not None
    )


def test_partition_is_lossless(clustered_cloud):
    root = build_pointcloud_octree(clustered_cloud, max_points_per_tile=5000)
    assert _total_points(root) == len(clustered_cloud)


def test_subdivides_large_cloud(clustered_cloud):
    root = build_pointcloud_octree(clustered_cloud, max_points_per_tile=5000)
    nodes = list(_walk(root))
    assert len(nodes) > 1  # actually built a tree, not a single tile


def test_all_nodes_refine_add(clustered_cloud):
    root = build_pointcloud_octree(clustered_cloud, max_points_per_tile=5000)
    assert all(n.refine == "ADD" for n in _walk(root))


def test_geometric_error_decreases_with_depth(clustered_cloud):
    root = build_pointcloud_octree(clustered_cloud, max_points_per_tile=5000)
    # A child's geometric error is never larger than its parent's.
    for n in _walk(root):
        for child in n.children.values():
            assert child.geometric_error <= n.geometric_error + 1e-6


def test_leaves_have_zero_geometric_error(clustered_cloud):
    root = build_pointcloud_octree(clustered_cloud, max_points_per_tile=5000)
    for n in _walk(root):
        if not n.children:
            assert n.geometric_error == 0.0


def test_small_cloud_is_single_tile():
    pts = np.random.rand(100, 3).astype(np.float32)
    root = build_pointcloud_octree(pts, max_points_per_tile=5000)
    assert not root.children
    assert len(root.content.pointclouds.positions) == 100


def test_max_depth_caps_tree(clustered_cloud):
    root = build_pointcloud_octree(
        clustered_cloud, max_points_per_tile=100, max_depth=2
    )

    def depth(n, d=0):
        return max([depth(c, d + 1) for c in n.children.values()], default=d)

    assert depth(root) <= 2


def test_write_tiled_v11(tmp_path, clustered_cloud):
    write_pointcloud_tiled(
        clustered_cloud, tmp_path, version="1.1", max_points_per_tile=5000, overwrite=True
    )
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == "1.1"
    assert len(list((tmp_path / "tiles").glob("*.glb"))) > 1


def test_write_tiled_v10(tmp_path, clustered_cloud):
    write_pointcloud_tiled(
        clustered_cloud, tmp_path, version="1.0", max_points_per_tile=5000, overwrite=True
    )
    assert len(list((tmp_path / "tiles").glob("*.pnts"))) > 1


def test_write_pointcloud_tiled_accepts_name(tmp_path, clustered_cloud):
    # write_pointcloud_tiled is documented as a convenience wrapper around
    # build_pointcloud_octree; name must reach the builder, not raise a
    # TypeError for an unexpected keyword.
    write_pointcloud_tiled(
        clustered_cloud, tmp_path, max_points_per_tile=5000, name="scan", overwrite=True,
    )
    assert (tmp_path / "tileset.json").exists()
