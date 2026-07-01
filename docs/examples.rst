Examples
========

Runnable scripts live in the ``examples/`` directory of the repository. The two
below are reproduced here in full.

Minimal buildings tileset
--------------------------

Tile a handful of building meshes into a 3D Tiles tileset
(``examples/minimal_buildings.py``):

.. code-block:: python

   import numpy as np
   from threedtiles_writer import MeshData, write_mesh_tiled, ecef_transform


   def box(cx, cy, height):
       """One building: a 10x10 m box at (cx, cy)."""
       s = 10.0
       v = np.array([
           [0, 0, 0], [s, 0, 0], [s, s, 0], [0, s, 0],
           [0, 0, height], [s, 0, height], [s, s, height], [0, s, height],
       ], dtype=np.float32)
       v[:, 0] += cx
       v[:, 1] += cy
       f = np.array([
           [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
           [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
           [0, 3, 7], [0, 7, 4], [1, 2, 6], [1, 6, 5],
       ], dtype=np.uint32)
       return MeshData(vertices=v, faces=f)


   buildings = [box(0, 0, 12), box(40, 10, 8), box(15, 60, 20), box(80, 75, 15)]
   attributes = {
       "height": np.array([12, 8, 20, 15], dtype=np.float32),
       "name":   ["A", "B", "C", "D"],
   }

   write_mesh_tiled(
       buildings, "output/city", attributes,
       strategy="quadtree", version="1.1",
       max_per_tile=2,                          # tiny so this small set subdivides
       transform=ecef_transform(8.55, 47.37),
       overwrite=True,
   )

Transforming data after the tree is built
-----------------------------------------

Build the tree, then bake a transform into every building's geometry before
writing (``examples/transform_after_build.py``):

.. code-block:: python

   import numpy as np
   from threedtiles_writer import (
       apply_to_tiles, bake_transform, build_mesh_tree, write_tileset_tree,
   )

   root = build_mesh_tree(buildings, strategy="quadtree", max_per_tile=2)

   # Lift +100 m and scale heights x2 (non-uniform scale in z).
   matrix = np.array([
       [1, 0, 0, 0],
       [0, 1, 0, 0],
       [0, 0, 2, 100],
       [0, 0, 0, 1],
   ], dtype=np.float64)

   def transform_tile(node):
       node.meshes = [bake_transform(m, matrix) for m in node.meshes]

   apply_to_tiles(root, transform_tile)         # data_only=True by default
   write_tileset_tree(root, "output/city_transformed", version="1.1", overwrite=True)

``bake_transform`` corrects normals via the inverse-transpose, so the non-uniform
z-scale stays visually correct. Because bounding volumes are recomputed from the
geometry at write time, the transformed positions are reflected automatically.
