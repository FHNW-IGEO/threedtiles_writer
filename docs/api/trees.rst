Tile trees & editing
====================

The :class:`~threedtiles_writer.TileNode` model, its :class:`~threedtiles_writer.TileContent`
payload kinds, the hierarchical writer, and the utilities for walking and
editing a tree before writing.

.. currentmodule:: threedtiles_writer

.. autoclass:: TileNode
   :members:

.. autoclass:: TileContent
   :members:

.. autoclass:: MeshContent
   :members:

.. autoclass:: PointCloudContent
   :members:

.. autofunction:: write_tileset_tree
.. autofunction:: iter_tile_nodes
.. autofunction:: apply_to_tiles
.. autofunction:: apply_tile_transforms
.. autofunction:: bake_transform
