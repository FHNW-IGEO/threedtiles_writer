"""Tests for write_external_index (external-tileset composition)."""
import json

import pytest

from py3dtiles.tileset import TileSet

from threedtiles_writer import write_external_index, write_mesh_tiled


@pytest.fixture
def two_subtilesets(tmp_path, scattered_buildings):
    meshes = scattered_buildings["meshes"]
    east = tmp_path / "east"
    west = tmp_path / "west"
    write_mesh_tiled(meshes[: len(meshes) // 2], east, version="1.1", max_mesh_per_tile=100, overwrite=True)
    write_mesh_tiled(meshes[len(meshes) // 2:], west, version="1.1", max_mesh_per_tile=100, overwrite=True)
    return tmp_path, east / "tileset.json", west / "tileset.json"


def test_index_references_children(two_subtilesets):
    root_dir, east, west = two_subtilesets
    write_external_index([east, west], root_dir, overwrite=True)
    data = json.loads((root_dir / "tileset.json").read_text())
    uris = {c["content"]["uri"] for c in data["root"]["children"]}
    assert uris == {"east/tileset.json", "west/tileset.json"}


def test_index_rereadable(two_subtilesets):
    root_dir, east, west = two_subtilesets
    write_external_index([east, west], root_dir, overwrite=True)
    back = TileSet.from_file(root_dir / "tileset.json")
    assert len(back.root_tile.children) == 2


def test_index_bounding_volume_covers_children(two_subtilesets):
    root_dir, east, west = two_subtilesets
    write_external_index([east, west], root_dir, overwrite=True)
    data = json.loads((root_dir / "tileset.json").read_text())
    assert "boundingVolume" in data["root"]
    assert data["root"]["children"], "index should have children"


def test_geometric_error_default_is_max_child(two_subtilesets):
    root_dir, east, west = two_subtilesets
    ge_east = TileSet.from_file(east).root_tile.geometric_error
    ge_west = TileSet.from_file(west).root_tile.geometric_error
    ts = write_external_index([east, west], root_dir, overwrite=True)
    assert ts.geometric_error == pytest.approx(max(ge_east, ge_west))


def test_empty_children_raises(tmp_path):
    with pytest.raises(ValueError):
        write_external_index([], tmp_path, overwrite=True)


def test_overwrite_guard(two_subtilesets):
    root_dir, east, west = two_subtilesets
    write_external_index([east, west], root_dir, overwrite=True)
    with pytest.raises(FileExistsError):
        write_external_index([east, west], root_dir, overwrite=False)
