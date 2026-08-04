"""End-to-end tests for the hierarchical (tree) tileset writer."""
import json

import numpy as np
import pygltflib
import pytest

from threedtiles_writer import MeshData, TileNode, write_tileset_tree
from threedtiles_writer.exceptions import Tiles3dWriterError, UnsupportedVersionError


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _box(offset: float) -> MeshData:
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float32,
    ) + offset
    f = np.array(
        [
            [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 3, 7], [0, 7, 4], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    return MeshData(vertices=v, faces=f)


def _three_level_tree() -> TileNode:
    """root (grouping) -> 2 mids (grouping) -> 1 leaf each."""
    leaf_a = TileNode.mesh(geometric_error=0.0, meshes=_box(0.0))
    leaf_b = TileNode.mesh(geometric_error=0.0, meshes=_box(10.0))
    mid_a = TileNode(geometric_error=10.0, children={"a": leaf_a})
    mid_b = TileNode(geometric_error=10.0, children={"b": leaf_b})
    return TileNode(geometric_error=100.0, children={"A": mid_a, "B": mid_b})


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def test_three_level_tree_writes_expected_files(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    assert (tmp_path / "tileset.json").exists()
    glb_files = list((tmp_path / "tiles").glob("*.glb"))
    assert len(glb_files) == 2  # only the two leaves carry geometry


def test_tree_nesting_is_preserved(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    root = data["root"]
    assert "content" not in root  # grouping node, no geometry
    assert len(root["children"]) == 2
    mid = root["children"][0]
    assert len(mid["children"]) == 1
    leaf = mid["children"][0]
    assert leaf["content"]["uri"].endswith(".glb")
    assert "children" not in leaf  # leaf


def test_geometric_error_per_node(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["geometricError"] == pytest.approx(100.0)
    root = data["root"]
    assert root["geometricError"] == pytest.approx(100.0)
    assert root["children"][0]["geometricError"] == pytest.approx(10.0)
    assert root["children"][0]["children"][0]["geometricError"] == pytest.approx(0.0)


def test_refine_default_and_override(tmp_path):
    leaf = TileNode.mesh(geometric_error=0.0, meshes=_box(0.0), refine="ADD")
    root = TileNode(geometric_error=10.0, children={"a": leaf})
    write_tileset_tree(root, tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["root"]["refine"] == "REPLACE"  # default
    assert data["root"]["children"][0]["refine"] == "ADD"  # overridden


# ---------------------------------------------------------------------------
# Bounding volumes
# ---------------------------------------------------------------------------

def test_every_content_tile_has_bounding_volume(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())

    def walk(tile):
        assert "boundingVolume" in tile
        for child in tile.get("children", []):
            walk(child)

    walk(data["root"])


def test_root_box_encloses_descendants(tmp_path):
    # box A occupies [0,1]^3, box B occupies [10,11]^3 -> union [0,11]^3
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    box = data["root"]["boundingVolume"]["box"]
    center = np.array(box[:3])
    half_x, half_y, half_z = abs(box[3]), abs(box[7]), abs(box[11])
    np.testing.assert_allclose(center, [5.5, 5.5, 5.5], atol=1e-4)
    np.testing.assert_allclose([half_x, half_y, half_z], [5.5, 5.5, 5.5], atol=1e-4)


# ---------------------------------------------------------------------------
# Lazy loading
# ---------------------------------------------------------------------------

def test_lazy_loader_invoked_once(tmp_path):
    calls = {"n": 0}

    def loader():
        calls["n"] += 1
        return _box(0.0)

    leaf = TileNode.mesh(geometric_error=0.0, load=loader)
    root = TileNode(geometric_error=10.0, children={"a": leaf})
    write_tileset_tree(root, tmp_path, version="1.1", overwrite=True)
    assert calls["n"] == 1


def test_lazy_and_eager_produce_same_tileset(tmp_path):
    eager_root = TileNode(
        geometric_error=10.0,
        children={"a": TileNode.mesh(geometric_error=0.0, meshes=_box(2.0))},
    )
    lazy_root = TileNode(
        geometric_error=10.0,
        children={"a": TileNode.mesh(geometric_error=0.0, load=lambda: _box(2.0))},
    )
    eager_dir = tmp_path / "eager"
    lazy_dir = tmp_path / "lazy"
    write_tileset_tree(eager_root, eager_dir, version="1.1", overwrite=True)
    write_tileset_tree(lazy_root, lazy_dir, version="1.1", overwrite=True)

    eager_json = json.loads((eager_dir / "tileset.json").read_text())
    lazy_json = json.loads((lazy_dir / "tileset.json").read_text())
    # Drop volatile asset metadata (created_date) before comparing.
    eager_json["asset"].pop("extras", None)
    lazy_json["asset"].pop("extras", None)
    assert eager_json["root"] == lazy_json["root"]


# ---------------------------------------------------------------------------
# Spec versions / content validity
# ---------------------------------------------------------------------------

def test_v11_content_is_valid_gltf(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))
    assert gltf.meshes, "GLB tile should contain a mesh"


def test_v10_content_is_b3dm(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.0", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == "1.0"
    b3dm_path = next((tmp_path / "tiles").glob("*.b3dm"))
    assert b3dm_path.read_bytes()[:4] == b"b3dm"


def test_attributes_round_trip_v11(tmp_path):
    """Per-node attributes flow into EXT_structural_metadata for that tile."""
    heights = np.array([10.0, 20.0], dtype=np.float32)
    leaf = TileNode.mesh(
        geometric_error=0.0,
        meshes=[_box(0.0), _box(3.0)],
        attributes={"height": heights},
    )
    root = TileNode(geometric_error=10.0, children={"a": leaf})
    write_tileset_tree(root, tmp_path, version="1.1", overwrite=True)

    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))
    ext = gltf.extensions["EXT_structural_metadata"]
    pt = ext["propertyTables"][0]
    assert pt["count"] == 2
    bv = gltf.bufferViews[pt["properties"]["height"]["values"]]
    blob = bytes(gltf.binary_blob())
    recovered = np.frombuffer(
        blob[bv.byteOffset: bv.byteOffset + bv.byteLength], dtype=np.float32
    )
    np.testing.assert_allclose(recovered, heights, rtol=1e-5)


def test_no_data_round_trip_v11(tmp_path):
    """`write_tileset_tree`'s `no_data` reaches each node's schema, keeping
    an int column int-typed instead of promoting to float for a sentinel."""
    sentinel = np.iinfo(np.int64).min
    ids = np.array([7, sentinel], dtype=np.int64)
    leaf = TileNode.mesh(
        geometric_error=0.0,
        meshes=[_box(0.0), _box(3.0)],
        attributes={"egid": ids},
    )
    root = TileNode(geometric_error=10.0, children={"a": leaf})
    write_tileset_tree(
        root, tmp_path, version="1.1", overwrite=True, no_data={"egid": int(sentinel)}
    )

    glb_path = next((tmp_path / "tiles").glob("*.glb"))
    gltf = pygltflib.GLTF2().load(str(glb_path))
    ext = gltf.extensions["EXT_structural_metadata"]
    schema_classes = ext["schema"]["classes"]
    prop = next(iter(schema_classes.values()))["properties"]["egid"]
    assert prop["componentType"] == "INT64"
    assert prop["noData"] == int(sentinel)


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

def test_root_transform_written(tmp_path):
    from threedtiles_writer import ecef_transform

    T = ecef_transform(8.55, 47.37)
    leaf = TileNode.mesh(geometric_error=0.0, meshes=_box(0.0))
    root = TileNode(geometric_error=10.0, transform=T, children={"a": leaf})
    write_tileset_tree(root, tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    written = data["root"]["transform"]
    assert len(written) == 16
    np.testing.assert_allclose(written, T.flatten("F"), rtol=1e-6)


# ---------------------------------------------------------------------------
# Grouping nodes / errors / overwrite
# ---------------------------------------------------------------------------

def test_grouping_node_has_no_content_but_has_volume(tmp_path):
    write_tileset_tree(_three_level_tree(), tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    mid = data["root"]["children"][0]
    assert "content" not in mid
    assert "boundingVolume" in mid


def test_node_with_geometry_and_children(tmp_path):
    """A node may carry both its own content (coarse LOD) and refine to children."""
    leaf = TileNode.mesh(geometric_error=0.0, meshes=_box(0.0))
    root = TileNode.mesh(geometric_error=50.0, meshes=_box(0.0), children={"a": leaf})
    write_tileset_tree(root, tmp_path, version="1.1", overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert "content" in data["root"]
    assert len(data["root"]["children"]) == 1


def test_empty_node_raises(tmp_path):
    bad = TileNode(geometric_error=10.0)  # no geometry, no children
    with pytest.raises(Tiles3dWriterError):
        write_tileset_tree(bad, tmp_path, version="1.1", overwrite=True)


def test_overwrite_false_raises_when_exists(tmp_path):
    tree = _three_level_tree()
    write_tileset_tree(tree, tmp_path, version="1.1", overwrite=True)
    with pytest.raises(FileExistsError):
        write_tileset_tree(tree, tmp_path, version="1.1", overwrite=False)


def test_unsupported_version_raises(tmp_path):
    with pytest.raises(UnsupportedVersionError):
        write_tileset_tree(_three_level_tree(), tmp_path, version="2.0", overwrite=True)


def test_unsupported_version_writes_nothing(tmp_path):
    """Version is validated before any files are created."""
    with pytest.raises(UnsupportedVersionError):
        write_tileset_tree(_three_level_tree(), tmp_path, version="9.9", overwrite=True)
    assert not (tmp_path / "tileset.json").exists()
    assert not (tmp_path / "tiles").exists()


def test_to_spec_version_maps_supported():
    from py3dtiles.tileset.tileset import SpecVersion

    from threedtiles_writer.tiling import to_spec_version

    assert to_spec_version("1.0") is SpecVersion.V1_0
    assert to_spec_version("1.1") is SpecVersion.V1_1


@pytest.mark.parametrize("bad", ["2.0", "1", "1.2", "", "v1.1"])
def test_to_spec_version_rejects_unsupported(bad):
    from threedtiles_writer.tiling import to_spec_version

    with pytest.raises(UnsupportedVersionError):
        to_spec_version(bad)


def test_build_tileset_rejects_unsupported_version():
    from threedtiles_writer.tiling import build_tileset

    with pytest.raises(UnsupportedVersionError):
        build_tileset("3.0", geometric_error=100.0, refine="REPLACE", transform=None)
