"""Example: transform the geometry after the tile tree is built.

``build_mesh_tree`` returns a ``TileNode`` tree you can walk and edit before
writing. Here we bake a transform into every building's geometry with
``apply_to_tiles`` + ``bake_transform``, then write the tileset.

(If you only want to *place* tiles without moving the geometry, set a per-tile
transform with ``apply_tile_transforms`` instead — see the note at the bottom.)

Run::

    python examples/transform_after_build.py
"""
import numpy as np

from threedtiles_writer import (
    MeshData,
    apply_to_tiles,
    bake_transform,
    build_mesh_tree,
    write_tileset_tree,
)


def box(cx: float, cy: float, height: float) -> MeshData:
    """One building: a 10x10 m box at (cx, cy)."""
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
    buildings = [box(0, 0, 12), box(40, 10, 8), box(15, 60, 20), box(80, 75, 15)]

    # 1. Build the tile tree (nothing written yet).
    root = build_mesh_tree(buildings, strategy="quadtree", max_mesh_per_tile=2)

    # 2. Define a transform to bake into the geometry:
    #    lift everything 100 m and scale heights x2 (non-uniform scale in z).
    matrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 2, 100],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )

    # 3. Walk the tree and bake the transform into each tile's meshes.
    #    bake_transform corrects normals via the inverse-transpose, so the
    #    non-uniform z-scale stays visually correct.
    def transform_tile(node):
        node.content.meshes = [bake_transform(m, matrix) for m in node.content.meshes]

    apply_to_tiles(root, transform_tile)  # data_only=True by default

    # 4. Write. Bounding volumes are recomputed from the (transformed) geometry.
    write_tileset_tree(root, "output/city_transformed", version="1.1", overwrite=True)
    print("Wrote output/city_transformed/tileset.json")

    # Alternative: instead of moving geometry, set a per-tile placement matrix
    # (composes down the tree; do NOT also bake the same matrix):
    #
    #     from threedtiles_writer import apply_tile_transforms
    #     apply_tile_transforms(root, lambda node: matrix)


if __name__ == "__main__":
    main()
