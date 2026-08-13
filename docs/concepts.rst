Concepts and background
=======================

This page explains the ideas the package is built on: the feature model, the two
spec versions, coordinate conventions, and how level-of-detail refinement works.
You do not need to read it to use the package, but it will help you interpret
the output and choose the right options.

The feature model
-----------------

A **feature** is the unit of identity and metadata in 3D Tiles — the thing a
viewer highlights on click and attaches attributes to. In this package one input
object is one feature:

* one :class:`~threedtiles_writer.MeshData` = one feature (one ``_BATCHID`` in 1.0,
  one ``_FEATURE_ID_0`` in 1.1), and
* one :class:`~threedtiles_writer.PointCloudData` = one feature.

Attributes are supplied as a column-oriented dict; every column has exactly one
value per feature. Building tilers slice these columns per tile automatically.

Spec versions
-------------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Aspect
     - 3D Tiles 1.0
     - 3D Tiles 1.1
   * - Mesh content
     - B3DM
     - GLB
   * - Point content
     - PNTS
     - glTF ``POINTS`` primitive
   * - Metadata
     - Batch Table (JSON + binary)
     - ``EXT_mesh_features`` + ``EXT_structural_metadata``
   * - JSON-typed attributes
     - supported
     - not supported (structural metadata is strongly typed)

Both versions are written from the same inputs; choose with the function you call
(``*_v1_0`` vs ``*_v1_1``) or the ``version`` argument on the tilers.

Coordinate conventions
----------------------

Tileset CRS
   Right-handed, **z-up**. Bounding volumes and ``tile.transform`` are always
   expressed here. For georeferenced tilesets this is ECEF (EPSG:4978), in
   metres.

glTF payload CRS
   Right-handed, **y-up** — the glTF 2.0 default. The writers rotate z-up input
   to y-up for B3DM/GLB payloads and keep bounding volumes in z-up. Pass
   ``up_axis="y"`` if your input is already y-up.

PNTS positions
   An exception: PNTS point positions live directly in the z-up tileset CRS and
   are **not** rotated.

Keep geometry in a **local** frame (small coordinates) and place the whole
tileset with a ``transform``. :func:`~threedtiles_writer.ecef_transform` builds
a georeferenced east-north-up matrix; see :doc:`user_guide` and the transforms
API.

Coordinates stay full-precision (``float64``) through the pipeline and are
only quantized to the glTF/PNTS-mandated ``float32`` once, at write time, so
a tile far from the local origin can still lose meaningful precision there —
see :ref:`precision` for the warning this triggers and how to tune it.

Refinement and geometric error
------------------------------

A tileset is a tree. Each tile has a **geometric error** — the error incurred if
it is rendered instead of refining to its children — which drives when a viewer
loads more detail. **Refinement** is either:

* ``REPLACE`` — children replace the parent (used for meshes / buildings), or
* ``ADD`` — children add detail on top of the parent (the point-cloud
  convention).

The spatial tilers set sensible geometric errors and refine modes automatically;
with :func:`~threedtiles_writer.write_tileset_tree` you set them per node.
