Spatial tiling
==============

Builders that partition many features into a level-of-detail
:class:`~threedtiles_writer.TileNode` tree, plus their one-call write wrappers.

.. currentmodule:: threedtiles_writer

Building meshes
---------------

.. autofunction:: build_mesh_tree
.. autofunction:: write_mesh_tiled

Point clouds
------------

.. autofunction:: build_pointcloud_octree
.. autofunction:: write_pointcloud_tiled
