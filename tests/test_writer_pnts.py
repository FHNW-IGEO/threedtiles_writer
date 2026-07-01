"""End-to-end tests for the 3D Tiles 1.0 PNTS point-cloud writer."""
import json

import numpy as np

from py3dtiles.tileset.content.pnts import Pnts

from threedtiles_writer import write_pointcloud_v1_0


def test_creates_files(tmp_path, simple_cloud):
    write_pointcloud_v1_0(simple_cloud, tmp_path, overwrite=True)
    assert (tmp_path / "tileset.json").exists()
    assert len(list((tmp_path / "tiles").glob("*.pnts"))) == 1


def test_tileset_version_1_0(tmp_path, simple_cloud):
    write_pointcloud_v1_0(simple_cloud, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["asset"]["version"] == "1.0"
    assert data["root"]["content"]["uri"].endswith(".pnts")


def test_default_refine_is_add(tmp_path, simple_cloud):
    write_pointcloud_v1_0(simple_cloud, tmp_path, overwrite=True)
    data = json.loads((tmp_path / "tileset.json").read_text())
    assert data["root"]["refine"] == "ADD"


def test_pnts_roundtrip_point_count(tmp_path, simple_cloud):
    write_pointcloud_v1_0(simple_cloud, tmp_path, overwrite=True)
    p = next((tmp_path / "tiles").glob("*.pnts"))
    pnts = Pnts.from_array(np.fromfile(str(p), dtype=np.uint8))
    assert pnts.body.feature_table.header.points_length == len(simple_cloud)


def test_multi_cloud_single_tile(tmp_path, two_clouds):
    write_pointcloud_v1_0(two_clouds, tmp_path, attributes={"label": ["a", "b"]}, overwrite=True)
    assert len(list((tmp_path / "tiles").glob("*.pnts"))) == 1


def test_no_colors_ok(tmp_path):
    pts = np.random.rand(50, 3).astype(np.float32)
    write_pointcloud_v1_0(pts, tmp_path, overwrite=True)
    p = next((tmp_path / "tiles").glob("*.pnts"))
    pnts = Pnts.from_array(np.fromfile(str(p), dtype=np.uint8))
    assert pnts.body.feature_table.header.points_length == 50
