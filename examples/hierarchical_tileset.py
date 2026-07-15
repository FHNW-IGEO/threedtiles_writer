"""Example: write a hierarchical (LOD) 3D Tiles tileset with ``write_tileset_tree``.

This builds a small two-district city as a 3-level tile tree:

    root (georeferenced grouping node)
    ├── district_north  (grouping node)
    │   ├── building_A   (leaf, eager geometry + attributes)
    │   └── building_B   (leaf, eager geometry + attributes)
    └── district_south  (grouping node)
        └── building_C   (leaf, **lazy** geometry via a load callable)

Run it:

    python examples/hierarchical_tileset.py

It writes ``output/hierarchical/`` containing ``tileset.json`` and one GLB per
building, then prints the resulting tile structure.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from threedtiles_writer import (
    MeshData,
    TileNode,
    ecef_transform,
    write_tileset_tree,
)


def make_box(offset: float, size: float = 1.0) -> MeshData:
    """A unit cube (z-up) translated by ``offset`` on all axes."""
    v = np.array(
        [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ],
        dtype=np.float32,
    ) * size + offset
    f = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # bottom
            [4, 5, 6], [4, 6, 7],  # top
            [0, 1, 5], [0, 5, 4],  # front
            [2, 3, 7], [2, 7, 6],  # back
            [0, 3, 7], [0, 7, 4],  # left
            [1, 2, 6], [1, 6, 5],  # right
        ],
        dtype=np.uint32,
    )
    return MeshData(vertices=v, faces=f)


def build_tree() -> TileNode:
    """Assemble the input tile tree."""
    # --- Leaves: finest LOD, geometric_error = 0 -------------------------
    building_a = TileNode.mesh(
        geometric_error=0.0,
        meshes=make_box(0.0),
        attributes={
            "name": ["building_A"],
            "height": np.array([12.0], dtype=np.float32),
            "floors": np.array([4], dtype=np.int32),
        },
    )
    building_b = TileNode.mesh(
        geometric_error=0.0,
        meshes=make_box(3.0),
        attributes={
            "name": ["building_B"],
            "height": np.array([25.0], dtype=np.float32),
            "floors": np.array([8], dtype=np.int32),
        },
    )

    # building_C uses a LAZY loader: the geometry is produced only when the
    # node is visited during writing, then released. In a real pipeline this
    # would read from disk / a database instead of building in memory.
    def load_building_c() -> MeshData:
        print("    [lazy] loading building_C geometry on demand")
        return make_box(20.0, size=2.0)

    building_c = TileNode.mesh(
        geometric_error=0.0,
        load=load_building_c,
        attributes={
            "name": ["building_C"],
            "height": np.array([40.0], dtype=np.float32),
            "floors": np.array([12], dtype=np.int32),
        },
    )

    # --- Grouping nodes: no geometry, only children ----------------------
    # Their bounding volumes are computed automatically from their children.
    district_north = TileNode(
        geometric_error=20.0,
        children={"building_A": building_a, "building_B": building_b},
    )
    district_south = TileNode(
        geometric_error=20.0,
        children={"building_C": building_c},
    )

    # --- Root: carries the georeferencing transform for the whole tileset
    return TileNode(
        geometric_error=100.0,
        transform=ecef_transform(lon_deg=8.55, lat_deg=47.37),  # Zurich, roughly
        children={"district_north": district_north, "district_south": district_south},
    )


def print_structure(tile: dict, indent: int = 0) -> None:
    """Pretty-print the tile hierarchy from a parsed tileset.json."""
    pad = "  " * indent
    ge = tile["geometricError"]
    uri = tile.get("content", {}).get("uri", "(none) - grouping node")
    print(f"{pad}- GE={ge:<6g} content={uri}")
    for child in tile.get("children", []):
        print_structure(child, indent + 1)


def main() -> None:
    out_dir = Path("output/hierarchical")
    root = build_tree()

    print(f"Writing hierarchical tileset to {out_dir}/ ...")
    write_tileset_tree(root, out_dir, version="1.1", overwrite=True)

    tileset = json.loads((out_dir / "tileset.json").read_text())
    glb_files = sorted(p.name for p in (out_dir / "tiles").glob("*.glb"))

    print("\nWrote content files:", glb_files)
    print(f"Tileset geometricError: {tileset['geometricError']}")
    print("\nTile structure:")
    print_structure(tileset["root"])

    # The root bounding volume encloses every descendant; the transform places
    # the whole local frame onto the WGS-84 ellipsoid.
    print("\nRoot transform present:", "transform" in tileset["root"])


if __name__ == "__main__":
    main()
