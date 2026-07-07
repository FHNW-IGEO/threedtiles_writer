"""Minimal example: tile a handful of building meshes into a 3D Tiles tileset.

Each building mesh is one feature. ``write_mesh_tiled`` partitions the buildings
in the xy-plane (quadtree or k-d tree) and writes a complete tileset you can load
in CesiumJS.

Run::

    python examples/minimal_buildings.py

Output::

    output/city/tileset.json
    output/city/tiles/*.glb
"""
import numpy as np

from threedtiles_writer import MeshData, write_mesh_tiled, ecef_transform


def box(cx: float, cy: float, height: float) -> MeshData:
    """One building: a 10x10 m box at (cx, cy) with the given height."""
    s = 10.0
    v = np.array(
        [
            [0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0],
            [0, 0, height], [s, 0, height], [s, s, height], [0, s, height],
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


def main() -> None:
    # A few buildings scattered in the xy-plane; each becomes one feature.
    buildings = [box(0, 0, 12), box(40, 10, 8), box(15, 60, 20), box(80, 75, 15)]
    attributes = {
        "height": np.array([12, 8, 20, 15], dtype=np.float32),
        "name": ["A", "B", "C", "D"],
    }

    write_mesh_tiled(
        buildings,
        "output/city",
        attributes,
        strategy="quadtree",                      # or "kdtree"
        version="1.1",                            # or "1.0" for B3DM tiles
        max_mesh_per_tile=2,                           # tiny so this small set subdivides
        transform=ecef_transform(8.55, 47.37),    # near Zurich; drop for local coords
        overwrite=True,
    )
    print("Wrote output/city/tileset.json")


if __name__ == "__main__":
    main()
