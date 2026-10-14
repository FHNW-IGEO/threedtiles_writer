Changelog
=========

All notable changes to this project are documented here. The format is loosely
based on `Keep a Changelog <https://keepachangelog.com/>`_ and the project
follows `Semantic Versioning <https://semver.org/>`_.

Unreleased
----------

* Mesh writers (1.0 and 1.1) now write 16-bit (``UNSIGNED_SHORT``) glTF
  indices for tiles with fewer than 65,535 vertices, and 32-bit otherwise.
  This works around the CesiumJS ``debugWireframe`` bug `CesiumGS/cesium#13815
  <https://github.com/CesiumGS/cesium/issues/13815>`_ and makes tiles smaller
  — see :ref:`index-dtype-plan`. Existing tilesets keep 32-bit indices until
  regenerated.

* **Behaviour change:** vertex/point coordinates (:attr:`MeshData.vertices
  <threedtiles_writer.MeshData.vertices>`,
  :attr:`PointCloudData.positions <threedtiles_writer.PointCloudData.positions>`)
  are now held as ``float64`` through the whole pipeline and only quantized to
  ``float32`` once, at write time, rather than on every intermediate step
  (construction, rotation, baked transforms) — see :ref:`precision` for
  details.
* Every writer now accepts a ``precision_warning_threshold_m`` keyword
  (default ``1e-3`` m) and warns if that final ``float32`` cast loses more
  precision than the threshold; pass ``None`` to disable.

0.1.0
-----

Initial release.

* Mesh writers for 3D Tiles 1.0 (B3DM + Batch Table) and 1.1 (GLB +
  ``EXT_mesh_features`` / ``EXT_structural_metadata``), one feature per mesh, with
  numeric / string / boolean attributes.
* Point-cloud writers for 3D Tiles 1.0 (PNTS) and 1.1 (glTF ``POINTS``), plus an
  octree LOD tiler (:func:`~threedtiles_writer.write_pointcloud_tiled`).
* Building mesh tiler with quadtree and k-d tree strategies, a count
  (``max_mesh_per_tile``) and spatial-extent (``max_size_m``) leaf budget, and
  an optional LOD toggle (:func:`~threedtiles_writer.build_mesh_tree` /
  :func:`~threedtiles_writer.write_mesh_tiled`).
* Hierarchical tree writer (:func:`~threedtiles_writer.write_tileset_tree`) with
  streaming, low-memory tile writing.
* Tile-tree editing utilities: :func:`~threedtiles_writer.iter_tile_nodes`,
  :func:`~threedtiles_writer.apply_to_tiles`,
  :func:`~threedtiles_writer.apply_tile_transforms`, and
  :func:`~threedtiles_writer.bake_transform`.
* Tileset composition via :func:`~threedtiles_writer.write_external_index`.
* Georeferencing helpers (:func:`~threedtiles_writer.ecef_transform`,
  :func:`~threedtiles_writer.geographic_to_geocentric`).
* 3D Gaussian splatting is delegated to an external tool (see :doc:`splatting`).
