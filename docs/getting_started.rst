Getting started
===============

This page walks through the main entry points and the most common tasks. If you
have not installed the package yet, see :doc:`installation`.

The entry points
----------------

Everything is re-exported from the top-level :mod:`threedtiles_writer` package. The
writers come in matched 1.0 / 1.1 pairs:

* :func:`~threedtiles_writer.write_tileset_v1_0` /
  :func:`~threedtiles_writer.write_tileset_v1_1` — write meshes into a single tile.
* :func:`~threedtiles_writer.write_pointcloud_v1_0` /
  :func:`~threedtiles_writer.write_pointcloud_v1_1` — write point clouds into a
  single tile.
* :func:`~threedtiles_writer.write_tileset_tree` — write an explicit
  :class:`~threedtiles_writer.TileNode` tree (level-of-detail hierarchy).
* :func:`~threedtiles_writer.write_mesh_tiled` /
  :func:`~threedtiles_writer.write_pointcloud_tiled` — build a spatial LOD tileset
  from many features in one call.

Importing
---------

.. code-block:: python

   from threedtiles_writer import (
       MeshData, PointCloudData,
       write_tileset_v1_0, write_tileset_v1_1,
       write_pointcloud_v1_0, write_pointcloud_v1_1,
       ecef_transform,
   )

The feature convention
----------------------

One :class:`~threedtiles_writer.MeshData` (or
:class:`~threedtiles_writer.PointCloudData`) is **one feature** — one row in the
attribute table, one batch/feature id in the output. Pass a single object or a
list; each list element becomes its own feature.

Attributes are a column-oriented dict with exactly one value per feature:

.. code-block:: python

   attributes = {
       "height": np.array([15.0, 9.0], dtype=np.float32),  # numeric SCALAR
       "name":   ["A", "B"],                               # string
       "active": [True, False],                            # boolean
   }

A first tileset
---------------

.. code-block:: python

   import numpy as np
   from threedtiles_writer import MeshData, write_tileset_v1_1, ecef_transform

   vertices = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.5, 1]], np.float64)
   faces    = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], np.uint32)
   mesh = MeshData(vertices=vertices, faces=faces, name="building_A")

   write_tileset_v1_1(
       mesh, "output/v11",
       attributes={"height": np.array([15.0], np.float32), "name": ["building_A"]},
       transform=ecef_transform(8.55, 47.37),
   )

Swap ``write_tileset_v1_1`` for ``write_tileset_v1_0`` to emit a ``.b3dm`` tile
instead of ``.glb``.

Where to next
-------------

* Coordinate conventions and the spec-version differences → :doc:`concepts`
* Meshes, point clouds, spatial tiling, and tree editing → :doc:`user_guide`
* Complete, runnable scripts → :doc:`examples`
