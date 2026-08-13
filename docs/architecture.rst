Package structure
=================

This page describes how the package is laid out and how the pieces fit together.
It is aimed at contributors and anyone who wants to understand or extend the
internals.

Module layout
-------------

.. code-block:: text

   src/threedtiles_writer/
   ├── __init__.py            # re-exports the public API
   ├── mesh.py                # MeshData + as_mesh_data / normalize_mesh_input
   ├── pointcloud.py          # PointCloudData + adapters
   ├── attributes.py          # classify/validate attribute columns -> ColumnInfo
   ├── transforms.py          # z-up<->y-up rotations, ecef_transform, helpers
   ├── tiling.py              # bounding box, concat_meshes / concat_pointclouds, build_tileset
   ├── writers/                   # format-specific binary content writers
   │   ├── metadata_gltf.py       # EXT_mesh_features / EXT_structural_metadata injection
   │   ├── batch_table_utils.py   # shared Batch Table builder (B3DM + PNTS)
   │   ├── writer_v10.py          # 3D Tiles 1.0 mesh writer (B3DM)
   │   ├── writer_v11.py          # 3D Tiles 1.1 mesh writer (GLB)
   │   ├── writer_pnts.py         # 3D Tiles 1.0 point-cloud writer (PNTS)
   │   └── writer_points_glb.py   # 3D Tiles 1.1 point-cloud writer (glTF POINTS)
   ├── tree.py                # TileNode, write_tileset_tree, tree-editing utilities
   ├── tiling_mesh.py         # build_mesh_tree / write_mesh_tiled (quadtree, k-d tree)
   ├── tiling_pointcloud.py   # build_pointcloud_octree / write_pointcloud_tiled
   ├── external_index.py      # write_external_index (compose tilesets)
   └── exceptions.py          # error hierarchy

The top-level :mod:`threedtiles_writer` package is a thin shell that re-exports the
public names, so everything is importable directly from ``threedtiles_writer``.

The pipeline
------------

All writers share the same four-stage pipeline, which is why point clouds and the
building tiler could be added as parallel tracks:

.. code-block:: text

   input model  ->  tiling helpers      ->  content writer   ->  tileset assembly
   MeshData /       concat + bounding        B3DM / GLB /         build_tileset /
   PointCloudData   box                      PNTS / POINTS        write_tileset_tree

Tiling is kept **separate from writing**: the spatial tilers
(:func:`~threedtiles_writer.build_mesh_tree`,
:func:`~threedtiles_writer.build_pointcloud_octree`) produce a
:class:`~threedtiles_writer.TileNode` tree, which
:func:`~threedtiles_writer.write_tileset_tree` then serialises — streaming each tile's
content to disk as the node is visited so peak memory stays close to a single
tile.

Public vs. internal
-------------------

**Public API** — everything in :doc:`api/index`, re-exported from
``threedtiles_writer``.

**Internal** — module-private helpers (prefixed with ``_``) such as the glTF
buffer/accessor builders in ``writers.metadata_gltf`` and the split functions in
``tiling_mesh``. These are documented in the source but are not part of the
stable API and may change.

Built on py3dtiles
------------------

The package builds on `py3dtiles <https://py3dtiles.org/v12.1.1/>`_ for tileset
assembly (``TileSet`` / ``Tile``, PNTS/B3DM containers, bounding volumes) and
`pygltflib <https://gitlab.com/dodgyville/pygltflib>`_ for glTF construction. The
3D Tiles 1.1 metadata extensions are injected as JSON following the CesiumGS
schemas, since pygltflib does not model them natively.
