threedtiles-writer
==================

**Write 3D Tiles tilesets from meshes, point clouds, and feature metadata.**

``threedtiles-writer`` is a Python package for turning triangulated meshes and point
clouds — with per-feature attributes — into `3D Tiles
<https://www.ogc.org/standard/3dtiles/>`_ tilesets for AR / web viewing. It
supports both **3D Tiles 1.0** (OGC 18-053r2) and **3D Tiles 1.1**
(OGC 22-025r4) and is built on top of `py3dtiles
<https://py3dtiles.org/v12.1.1/>`_ and `pygltflib
<https://gitlab.com/dodgyville/pygltflib>`_.

Overview
--------

**Content.** The package covers the main 3D Tiles content types from Python:

* **Meshes** — one :class:`~threedtiles_writer.MeshData` per feature, written as
  B3DM + Batch Table (1.0) or GLB + ``EXT_mesh_features`` /
  ``EXT_structural_metadata`` (1.1).
* **Point clouds** — one :class:`~threedtiles_writer.PointCloudData` per feature,
  written as PNTS (1.0) or a glTF ``POINTS`` primitive (1.1).
* **Spatial tiling** — an octree LOD tiler for large point clouds and a
  count-balanced quadtree / k-d tree tiler for many meshes spread across an
  area (buildings, trees, poles, ...).
* **Tree editing & composition** — walk a :class:`~threedtiles_writer.TileNode` tree
  to set transforms or bake them into geometry, and give several tilesets one
  entry point with an external index.

**Structure.** The top-level :mod:`threedtiles_writer` package re-exports the full
public API, so every function and class shown here is importable directly from
``threedtiles_writer``. Geometry is supplied as NumPy arrays; attributes are
column-oriented dicts with one value per feature; georeferencing is a 4×4
placement matrix. See :doc:`architecture` for the module layout.

**Intended use.** Export 3D building/object models, scans, and point clouds —
with attributes — as 3D Tiles for AR and web viewers such as CesiumJS, from
scriptable, batch-capable Python.

.. rubric:: Content types at a glance

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Content
     - 3D Tiles 1.0
     - 3D Tiles 1.1
   * - Meshes
     - B3DM + Batch Table
     - GLB + structural metadata
   * - Point clouds
     - PNTS
     - glTF ``POINTS``
   * - Gaussian splatting
     - external tool
     - external tool

.. note::

   3D Gaussian splatting is **not** written by this package. It is produced by
   an external tool that targets the (still evolving) Cesium splat extension —
   see :doc:`splatting`.

.. rubric:: A 30-second example

.. code-block:: python

   import numpy as np
   from threedtiles_writer import MeshData, write_tileset_v1_1, ecef_transform

   vertices = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, 0.5, 1]], np.float64)
   faces    = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], np.uint32)
   mesh = MeshData(vertices=vertices, faces=faces, name="building_A")

   write_tileset_v1_1(
       mesh, "output/v11",
       attributes={"height": np.array([15.0], np.float32), "name": ["building_A"]},
       transform=ecef_transform(8.55, 47.37),   # place near Zurich
   )
   # -> output/v11/tileset.json + output/v11/tiles/tile_0.glb

Continue with :doc:`getting_started` for a guided tour, or jump straight to the
:doc:`api/index`.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   getting_started

.. toctree::
   :maxdepth: 2
   :caption: User guide

   concepts
   user_guide
   examples
   splatting
   architecture

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   building_docs
   changelog

Development and use of AI
-------------------------

This package was developed with the assistance of Claude (Anthropic), an AI
assistant, which was used for writing and reviewing code, tests and
documentation. The design, the validation and the release are the
responsibility of the author, who reviewed all changes. The correctness of
the output does not rest on this process but on the test suite, which reads
back the written tilesets and checks their geometry, metadata and structure
against the 3D Tiles 1.0 and 1.1 specifications.

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
