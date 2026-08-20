User guide
==========

This guide covers practical usage beyond the basics: meshes and metadata,
spatial tiling of meshes, point clouds, editing a tile tree, composing
tilesets, and georeferencing.

Meshes and metadata
-------------------

A :class:`~threedtiles_writer.MeshData` is one triangulated mesh = one feature, with
vertices in the local tileset frame (z-up by default).

.. code-block:: python

   import numpy as np
   from threedtiles_writer import MeshData, write_tileset_v1_1

   mesh = MeshData(
       vertices=np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]], np.float64),
       faces=np.array([[0, 1, 2]], np.uint32),
       name="triangle",
   )
   write_tileset_v1_1([mesh], "output/mesh", attributes={"height": [12.0]})

Accepted inputs (via :func:`~threedtiles_writer.as_mesh_data` /
:func:`~threedtiles_writer.normalize_mesh_input`): a ``MeshData``, a
``trimesh.Trimesh`` (with the ``trimesh`` extra), or a ``(vertices, faces)`` /
``(vertices, faces, normals)`` tuple. Numeric attribute arrays may be 1-D
(``SCALAR``) or 2-D with 2–4 columns (``VEC2``/``VEC3``/``VEC4``); strings and
booleans are supported in both spec versions.

If a numeric column uses a no_data_value to mean "no data" (e.g. ``-1`` for a
missing ``egid``), pass it via ``no_data`` — keyed by attribute name, in the
column's own type — to any writer:

.. code-block:: python

   attributes = {"egid": np.array([1234, -1, 5678], dtype=np.int32)}
   write_tileset_v1_1([mesh], "output/v11", attributes=attributes,
                       no_data={"egid": -1})

This annotates the 1.1 ``EXT_structural_metadata`` schema (``noData`` on the
property) so consumers know how to interpret the no_data_value — it does not
substitute or filter values, and the no_data_value must already be present in
the column data. 3D Tiles 1.0 Batch Tables have no ``noData`` concept, so
``write_tileset_v1_0`` accepts the argument for API symmetry but ignores it.

Hierarchical tilesets (LOD trees)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~threedtiles_writer.write_tileset_tree` traverses a tree of
:class:`~threedtiles_writer.TileNode` objects, writing each tile as the node is
visited and releasing its geometry immediately (bounded memory). Give a node a
``load`` callable instead of eager ``meshes`` to defer materialisation.

.. code-block:: python

   from threedtiles_writer import TileNode, write_tileset_tree

   leaf = TileNode.mesh(geometric_error=0.0, meshes=mesh)
   root = TileNode(geometric_error=50.0, children={"leaf": leaf})
   write_tileset_tree(root, "output/tree", version="1.1")

Meshes — spatial tiling
------------------------

For many meshes spread across an area — buildings, trees, poles, street
furniture, or any other object with a meaningful xy footprint —
:func:`~threedtiles_writer.write_mesh_tiled` /
:func:`~threedtiles_writer.build_mesh_tree` partition them into a level-of-detail
tree. Each mesh is assigned **whole** to one tile by its footprint centroid —
never clipped — so it keeps its single feature id and metadata row. Overhanging
geometry just enlarges that tile's bounding volume (overlapping tiles are
permitted by the spec).

.. code-block:: python

   from threedtiles_writer import write_mesh_tiled, ecef_transform

   write_mesh_tiled(
       meshes,                          # list[MeshData], one per feature
       "output/city",
       attributes={"height": heights},
       strategy="kdtree",              # "quadtree" | "kdtree"
       version="1.1",
       max_mesh_per_tile=1000,              # leaf budget (mesh count)
       max_size_m=500.0,                    # leaf budget (footprint extent, metres)
       transform=ecef_transform(8.55, 47.37),
   )

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * -
     - ``quadtree``
     - ``kdtree``
   * - Split
     - 4 equal xy quadrants (occupied only)
     - median split of the longer axis → 2
   * - Balances
     - area — uniform, addressable tiles
     - mesh **count** per tile
   * - Pick when
     - density is fairly even
     - density is uneven or sparse

A node keeps subdividing until it satisfies *every* budget that's set —
whichever is more restrictive wins. ``max_mesh_per_tile`` caps mesh count;
``max_size_m`` (``None`` by default) additionally caps the spatial extent of a
tile, which matters when density is uneven — a few widely-spaced meshes
can pass a count check yet still produce a huge tile. Both budgets are
best-effort: a single mesh (or coincident centroids) that can't be split
further is still emitted as a leaf even if it exceeds the budget.

LOD is opt-in via ``lod=True``: internal nodes then carry the most prominent
meshes (by footprint area) as a coarse ``REPLACE`` stand-in. With
``lod=False`` (default) internal nodes are pure grouping nodes and **all geometry
lives in the leaves** — a good fit when meshes are already simple.
``lod_keep`` caps how many meshes each internal node keeps (defaults to
``max_mesh_per_tile``).

An internal node's own geometric error is ``node_xy_extent * error_factor``
(default ``error_factor=0.5``); leaves always use ``0.0``. Both
:func:`~threedtiles_writer.build_mesh_tree` and
:func:`~threedtiles_writer.write_mesh_tiled` also accept ``name``, a label for
the root node used only in error messages (not written to the tile content or
``tileset.json``).

Point clouds
------------

A :class:`~threedtiles_writer.PointCloudData` holds positions and optional RGB/RGBA
colours, normals, and per-cloud attributes. 1.0 writes ``.pnts`` tiles; 1.1
writes a glTF ``POINTS`` primitive.

.. code-block:: python

   import numpy as np
   from threedtiles_writer import PointCloudData, write_pointcloud_v1_1

   positions = (np.random.rand(50_000, 3) * 100).astype(np.float64)
   colors    = (np.random.rand(50_000, 3) * 255).astype(np.uint8)
   write_pointcloud_v1_1(PointCloudData(positions, colors=colors), "output/pc")

For large clouds, :func:`~threedtiles_writer.write_pointcloud_tiled` builds an octree
where each node keeps one representative point per grid cell and pushes the rest
to its children, so **every point lands in exactly one tile** (additive
refinement, no duplication):

.. code-block:: python

   from threedtiles_writer import write_pointcloud_tiled

   points = (np.random.rand(5_000_000, 3) * 1000).astype(np.float64)
   write_pointcloud_tiled(points, "output/pc_tiled", version="1.1",
                          max_points_per_tile=50_000)

.. note::

   For plain large-LAS → 1.0 PNTS conversion without integrated metadata,
   py3dtiles' native out-of-core tiler (``py3dtiles convert``) is a faster path.

Both :func:`~threedtiles_writer.build_pointcloud_octree` and
:func:`~threedtiles_writer.write_pointcloud_tiled` also accept
``grid_resolution`` (cells per axis of the per-node subsampling grid; defaults
to roughly the cube root of ``max_points_per_tile``) and ``name`` (a root-node
label used only in error messages).

Editing the tile tree
---------------------

:func:`~threedtiles_writer.build_mesh_tree` and
:func:`~threedtiles_writer.build_pointcloud_octree` return a
:class:`~threedtiles_writer.TileNode` tree you can walk and mutate **before** writing.

.. code-block:: python

   from threedtiles_writer import (
       build_mesh_tree, apply_to_tiles, apply_tile_transforms,
       bake_transform, write_tileset_tree,
   )

   root = build_mesh_tree(meshes, strategy="quadtree")

   # Set a per-tile placement matrix (content tiles only):
   apply_tile_transforms(root, lambda node: my_matrix_for(node))

   # Or edit geometry in place with the general visitor:
   def move(node):
       node.content.meshes = [bake_transform(m, M) for m in node.content.meshes]
   apply_to_tiles(root, move)

   write_tileset_tree(root, "output/city", version="1.1")

.. warning::

   Tile transforms **compose down the tree**, and :func:`~threedtiles_writer.bake_transform`
   moves geometry directly — do not both bake a matrix and set the same matrix as
   a tile transform, or it is applied twice.

Composing tilesets
------------------

:func:`~threedtiles_writer.write_external_index` writes a thin root ``tileset.json``
that references existing sub-tilesets as external-tileset content, giving several
tilesets one entry point (its root bounding volume is the union of the children).

.. code-block:: python

   from threedtiles_writer import write_external_index

   write_external_index(
       ["out/east/tileset.json", "out/west/tileset.json"], "out", overwrite=True,
   )

Georeferencing
--------------

Keep geometry local and place the whole tileset with a ``transform``.
:func:`~threedtiles_writer.ecef_transform` builds a 4×4 east-north-up matrix on the
WGS-84 ellipsoid:

.. code-block:: python

   from threedtiles_writer import ecef_transform

   T = ecef_transform(8.55, 47.37, height_m=400.0)   # lon, lat, height
   # pass as transform=T to any writer

See :doc:`concepts` for the coordinate conventions behind this.

Per-tile recentering
~~~~~~~~~~~~~~~~~~~~~

A single root transform places the whole tileset, but every tile's vertices
are still expressed relative to that one origin. Over a large area, tiles far
from it end up with large coordinate values — exactly what the ``float32``
cast at write time is sensitive to (see :ref:`precision`).

:func:`~threedtiles_writer.apply_tile_transforms` lets each tile carry its
**own** placement transform instead, so you can recenter its geometry close
to zero first:

.. code-block:: python

   import numpy as np
   from threedtiles_writer import apply_tile_transforms, bake_transform

   def translation(v):
       T = np.eye(4)
       T[:3, 3] = v
       return T

   def recenter(node):
       verts = np.concatenate([m.vertices for m in node.content.meshes])
       origin = verts.mean(axis=0)
       node.content.meshes = [
           bake_transform(m, translation(-origin)) for m in node.content.meshes
       ]
       return translation(origin)          # becomes node.transform

   apply_tile_transforms(root, recenter)   # root still carries the ECEF matrix

Each tile now stores small, precision-safe coordinates around its own local
origin, and its ``transform`` moves it back to the right place. Because
:func:`~threedtiles_writer.apply_tile_transforms` visits every content node
directly and assigns its transform independently, you never have to compute
or thread a running matrix through the whole chain of ancestor nodes
yourself — grouping nodes you leave untouched stay at the identity, and the
renderer composes each tile's transform with its ancestors' (here just the
root's ECEF matrix) at load time. This is what "tile transforms compose down
the tree" (see the note on :func:`~threedtiles_writer.apply_tile_transforms`)
buys you: a two-term composition — root, then this one tile — regardless of
how many quadtree/k-d tree levels sit in between.

If you'd rather skip composition altogether, build the tree **without** a
root transform and return absolute ECEF matrices from ``transform_fn``
directly (e.g. by combining :func:`~threedtiles_writer.ecef_transform` with
each node's own centroid) — every tile's ``transform`` is then independently
correct, with no shared ancestor to reason about at all.

.. _precision:

Precision
---------

Vertex/point coordinates are carried as ``float64`` through the whole
pipeline — mesh and point-cloud storage, :func:`~threedtiles_writer.bake_transform`,
:func:`~threedtiles_writer.apply_tile_transforms`, the z-up/y-up rotation
helpers — and are only cast down to the glTF/PNTS-mandated ``float32`` once,
at the very end, inside each content writer. This means intermediate steps
(recentering, repeated edits) never compound rounding error.

That final cast is still unavoidable — glTF and PNTS both store positions as
``float32`` — so tiles whose coordinates are far from the local origin (e.g.
because a tile wasn't recentered before writing) still lose absolute
precision there. Every writer checks for this and emits a ``UserWarning`` if
the cast would lose more than 1 mm:

.. code-block:: python

   write_tileset_v1_1(mesh, "output/v11")
   # UserWarning: output/v11/tiles/tile_0.glb: casting coordinates to float32
   # loses up to 0.123 m of precision (threshold 0.001 m). Coordinates this far
   # from the origin likely need an additional recentering step ...

Adjust or disable the check with ``precision_warning_threshold_m`` (accepted
by every writer function, default ``1e-3`` metres, ``None`` to disable):

.. code-block:: python

   write_tileset_v1_1(mesh, "output/v11", precision_warning_threshold_m=None)
