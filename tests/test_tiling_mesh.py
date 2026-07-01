"""Tests for the building mesh quadtree / k-d tree tiler."""
import json

import numpy as np
import pytest

from threedtiles_writer import build_mesh_tree, iter_tile_nodes, write_mesh_tiled

STRATEGIES = ["quadtree", "kdtree"]


def _leaves(root):
    return [n for n in iter_tile_nodes(root) if not n.children]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_partition_is_lossless(scattered_buildings, strategy):
    meshes = scattered_buildings["meshes"]
    root = build_mesh_tree(meshes, strategy=strategy, max_per_tile=100)
    total = sum(len(n.meshes) for n in _leaves(root))
    assert total == len(meshes)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_subdivides(scattered_buildings, strategy):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy=strategy, max_per_tile=100)
    assert len(list(iter_tile_nodes(root))) > 1


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_leaf_budget_respected(scattered_buildings, strategy):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy=strategy, max_per_tile=100)
    # Leaves may exceed the budget only as an overflow bucket when a split can't
    # make progress; with scattered data every leaf should be within budget.
    assert all(len(n.meshes) <= 100 for n in _leaves(root))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_default_lod_off_internal_nodes_have_no_content(scattered_buildings, strategy):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy=strategy, max_per_tile=100)
    for n in iter_tile_nodes(root):
        if n.children:
            assert n.meshes is None  # grouping only; all data in leaves


def test_quadtree_max_four_children(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy="quadtree", max_per_tile=100)
    assert all(len(n.children) <= 4 for n in iter_tile_nodes(root))


def test_kdtree_binary(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy="kdtree", max_per_tile=100)
    assert all(len(n.children) <= 2 for n in iter_tile_nodes(root))


def test_kdtree_is_count_balanced(scattered_buildings):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy="kdtree", max_per_tile=100)
    sizes = [len(n.meshes) for n in _leaves(root)]
    # Median splits keep leaf sizes in a narrow band.
    assert max(sizes) - min(sizes) <= 100


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_geometric_error_decreases_with_depth(scattered_buildings, strategy):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy=strategy, max_per_tile=100)
    for n in iter_tile_nodes(root):
        for child in n.children.values():
            assert child.geometric_error <= n.geometric_error + 1e-6


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_leaves_zero_error(scattered_buildings, strategy):
    root = build_mesh_tree(scattered_buildings["meshes"], strategy=strategy, max_per_tile=100)
    assert all(n.geometric_error == 0.0 for n in _leaves(root))


def test_lod_internal_nodes_carry_bounded_content(scattered_buildings):
    root = build_mesh_tree(
        scattered_buildings["meshes"], strategy="quadtree",
        max_per_tile=100, lod=True, lod_keep=25,
    )
    internal = [n for n in iter_tile_nodes(root) if n.children]
    assert any(n.meshes is not None for n in internal)
    assert all(len(n.meshes) <= 25 for n in internal if n.meshes is not None)


def test_attributes_sliced_per_tile(scattered_buildings):
    meshes = scattered_buildings["meshes"]
    attrs = scattered_buildings["attributes"]
    root = build_mesh_tree(meshes, attrs, strategy="quadtree", max_per_tile=100)
    for leaf in _leaves(root):
        assert len(leaf.attributes["height"]) == len(leaf.meshes)
        assert len(leaf.attributes["fid"]) == len(leaf.meshes)
    # Every fid appears exactly once across leaves (lossless attribute partition).
    all_fids = np.concatenate([leaf.attributes["fid"] for leaf in _leaves(root)])
    assert sorted(all_fids.tolist()) == list(range(len(meshes)))


def test_max_depth_caps_tree(scattered_buildings):
    root = build_mesh_tree(
        scattered_buildings["meshes"], strategy="quadtree",
        max_per_tile=10, max_depth=2,
    )

    def depth(n, d=0):
        return max([depth(c, d + 1) for c in n.children.values()], default=d)

    assert depth(root) <= 2


def test_identical_centroids_terminate():
    # 50 identical boxes -> all same centroid -> must terminate as one leaf.
    from tests.conftest import _unit_box
    meshes = [_unit_box(0.0, 0.0) for _ in range(50)]
    root = build_mesh_tree(meshes, strategy="kdtree", max_per_tile=10)
    total = sum(len(n.meshes) for n in _leaves(root))
    assert total == 50


def test_bad_strategy_raises(scattered_buildings):
    with pytest.raises(ValueError):
        build_mesh_tree(scattered_buildings["meshes"], strategy="octree")


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("version,ext", [("1.0", ".b3dm"), ("1.1", ".glb")])
def test_write_mesh_tiled(tmp_path, scattered_buildings, strategy, version, ext):
    write_mesh_tiled(
        scattered_buildings["meshes"], tmp_path, scattered_buildings["attributes"],
        strategy=strategy, version=version, max_per_tile=100, overwrite=True,
    )
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == version
    assert data["root"]["refine"] == "REPLACE"
    assert len(list((tmp_path / "tiles").glob("*" + ext))) > 1
