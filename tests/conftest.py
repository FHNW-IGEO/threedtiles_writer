"""Shared fixtures for threedtiles_writer tests."""
import numpy as np
import pytest

from threedtiles_writer import MeshData, PointCloudData


@pytest.fixture
def simple_tetrahedron() -> MeshData:
    """A minimal valid mesh: 4 vertices, 4 triangular faces."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]],
        dtype=np.uint32,
    )
    return MeshData(vertices=vertices, faces=faces, name="tetra")


@pytest.fixture
def two_boxes() -> list[MeshData]:
    """Two axis-aligned unit boxes as separate MeshData objects."""
    def _box(offset: float) -> MeshData:
        # 8 corners of a unit box
        v = np.array(
            [
                [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
            ],
            dtype=np.float32,
        ) + offset
        # 12 triangles (2 per face × 6 faces)
        f = np.array(
            [
                [0,1,2],[0,2,3],  # bottom
                [4,5,6],[4,6,7],  # top
                [0,1,5],[0,5,4],  # front
                [2,3,7],[2,7,6],  # back
                [0,3,7],[0,7,4],  # left
                [1,2,6],[1,6,5],  # right
            ],
            dtype=np.uint32,
        )
        return MeshData(vertices=v, faces=f)

    return [_box(0.0), _box(5.0)]


@pytest.fixture
def simple_cloud() -> PointCloudData:
    """A small coloured point cloud: 200 points with RGB."""
    rng = np.random.default_rng(42)
    pts = (rng.random((200, 3)) * 10.0).astype(np.float32)
    rgb = (rng.random((200, 3)) * 255).astype(np.uint8)
    return PointCloudData(positions=pts, colors=rgb, name="cloud")


@pytest.fixture
def two_clouds() -> list[PointCloudData]:
    """Two separate coloured clouds (two features)."""
    rng = np.random.default_rng(7)
    out = []
    for i, off in enumerate((0.0, 20.0)):
        pts = (rng.random((100, 3)) * 5.0 + off).astype(np.float32)
        rgb = (rng.random((100, 3)) * 255).astype(np.uint8)
        out.append(PointCloudData(positions=pts, colors=rgb, name=f"cloud_{i}"))
    return out


@pytest.fixture
def clustered_cloud() -> np.ndarray:
    """A 50k-point clustered cloud (bare positions ndarray) that forces octree splits."""
    rng = np.random.default_rng(0)
    clusters = rng.random((30, 3)) * 100.0
    return (
        np.repeat(clusters, 2000, axis=0) + rng.normal(0, 0.5, (60000, 3))
    ).astype(np.float32)


def _unit_box(cx: float, cy: float, s: float = 0.8, h: float = 3.0) -> MeshData:
    """A small axis-aligned box building at (cx, cy)."""
    v = np.array(
        [
            [0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0],
            [0, 0, h], [s, 0, h], [s, s, h], [0, s, h],
        ],
        dtype=np.float32,
    )
    v[:, 0] += cx
    v[:, 1] += cy
    f = np.array(
        [
            [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 3, 7], [0, 7, 4], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    return MeshData(vertices=v, faces=f)


@pytest.fixture
def scattered_buildings() -> dict:
    """Many small box "buildings" clustered in xy, plus per-building attributes.

    Returns a dict with ``meshes`` (list[MeshData]) and ``attributes``
    (height + int32 feature id), so the same fixture works for both spec
    versions (int64 is unsupported by 1.0 batch tables).
    """
    rng = np.random.default_rng(1)
    centers = rng.random((25, 2)) * 40.0
    meshes = []
    heights = []
    for cx, cy in centers:
        for _ in range(20):
            jx, jy = rng.random(2) * 3.0
            h = float(2.0 + rng.random() * 8.0)
            meshes.append(_unit_box(cx + jx, cy + jy, h=h))
            heights.append(h)
    attributes = {
        "height": np.array(heights, dtype=np.float32),
        "fid": np.arange(len(meshes), dtype=np.int32),
    }
    return {"meshes": meshes, "attributes": attributes}


@pytest.fixture
def sample_attributes() -> dict:
    return {
        "height": np.array([10.0, 20.0], dtype=np.float32),
        "name": ["building_A", "building_B"],
        "floors": np.array([3, 5], dtype=np.int32),
    }
