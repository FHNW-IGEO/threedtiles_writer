API reference
=============

The complete public API of ``threedtiles-writer``. Every name below is re-exported
from the top-level :mod:`threedtiles_writer` package, so it is importable directly
from ``threedtiles_writer``.

.. currentmodule:: threedtiles_writer

.. rubric:: Meshes

.. autosummary::
   :nosignatures:

   MeshData
   as_mesh_data
   normalize_mesh_input
   write_tileset_v1_0
   write_tileset_v1_1

.. rubric:: Point clouds

.. autosummary::
   :nosignatures:

   PointCloudData
   as_pointcloud_data
   normalize_pointcloud_input
   write_pointcloud_v1_0
   write_pointcloud_v1_1

.. rubric:: Spatial tiling

.. autosummary::
   :nosignatures:

   build_mesh_tree
   write_mesh_tiled
   build_pointcloud_octree
   write_pointcloud_tiled

.. rubric:: Tile trees & editing

.. autosummary::
   :nosignatures:

   TileNode
   TileContent
   MeshContent
   PointCloudContent
   write_tileset_tree
   iter_tile_nodes
   apply_to_tiles
   apply_tile_transforms
   bake_transform

.. rubric:: Composition & transforms

.. autosummary::
   :nosignatures:

   write_external_index
   ecef_transform
   geographic_to_geocentric
   identity_transform

.. rubric:: Exceptions

.. autosummary::
   :nosignatures:

   Tiles3dWriterError
   InvalidMeshError
   InvalidPointCloudError
   InvalidAttributesError
   UnsupportedAttributeTypeError
   UnsupportedVersionError

.. toctree::
   :maxdepth: 2
   :caption: Modules

   meshes
   pointclouds
   tiling
   trees
   composition
   transforms
   exceptions
