# threedtiles-writer

[![CI](https://github.com/FHNW-IGEO/threedtiles_writer/actions/workflows/ci.yml/badge.svg)](https://github.com/FHNW-IGEO/threedtiles_writer/actions/workflows/ci.yml)

A Python package for writing [3D Tiles](https://www.ogc.org/standard/3dtiles/) tilesets from triangulated meshes, point clouds and feature metadata. Supports both **3D Tiles 1.0** (OGC 18-053r2) and **3D Tiles 1.1** (OGC 22-025r4) and is built on top of [py3dtiles v12](https://py3dtiles.org/v12.1.1/).

---

## Features

| Capability                                                      | 3D Tiles 1.0                | 3D Tiles 1.1                                    |
| --------------------------------------------------------------- | --------------------------- | ----------------------------------------------- |
| Tile content format                                             | B3DM                        | GLB                                             |
| Per-feature metadata                                            | Batch Table (JSON + binary) | `EXT_mesh_features` + `EXT_structural_metadata` |
| Numeric attributes (scalar, vec2–4)                             | ✓                           | ✓                                               |
| String attributes                                               | ✓                           | ✓                                               |
| Boolean attributes                                              | ✓                           | ✓                                               |
| Georeferencing (ECEF transform)                                 | ✓                           | ✓                                               |
| Axis conversion (z-up → y-up)                                   | ✓                           | ✓                                               |
| Hierarchical tilesets / LOD trees (`write_tileset_tree`)        | ✓                           | ✓                                               |
| Mesh tiling — quadtree / k-d tree (`write_mesh_tiled`)          | ✓                           | ✓                                               |
| Compose tilesets (`write_external_index`)                       | ✓                           | ✓                                               |
| Streaming tile-content writing (low memory)                     | ✓                           | ✓                                               |
| Normals (auto-computed or explicit)                             | ✓                           | ✓                                               |
| UV coordinates + materials                                      | ✓                           | ✓                                               |
| `trimesh.Trimesh` input adapter                                 | optional                    | optional                                        |
| **Point clouds**                                                | PNTS                        | GLB `POINTS`                                    |
| Point-cloud octree LOD tiling (`write_pointcloud_tiled`)        | ✓                           | ✓                                               |
| 3D Gaussian splatting                                           | external tool (see below)   | external tool (see below)                       |

---

## Installation

The package is not published on PyPI; install it directly from GitHub.

### From GitHub

```bash
pip install "git+https://github.com/FHNW-IGEO/threedtiles_writer.git"
```

### From source (for development)

```bash
git clone https://github.com/FHNW-IGEO/threedtiles_writer.git
cd threedtiles_writer
pip install -e .
```

### Optional extras

```bash
pip install "threedtiles-writer[trimesh] @ git+https://github.com/FHNW-IGEO/threedtiles_writer.git"  # trimesh adapter
pip install "threedtiles-writer[las] @ git+https://github.com/FHNW-IGEO/threedtiles_writer.git"      # LAS/LAZ ingestion
pip install "threedtiles-writer[ply] @ git+https://github.com/FHNW-IGEO/threedtiles_writer.git"      # PLY ingestion
```

From a source checkout, use `pip install -e ".[trimesh]"` (or `las`, `ply`,
`dev` for pytest + all extras).

**Runtime requirements:** Python ≥ 3.12, `py3dtiles>=12.1,<13`, `numpy`, `pygltflib`.

### Documentation

Full Sphinx documentation lives in [`docs/`](docs/) (Read the Docs config in
[`.readthedocs.yaml`](.readthedocs.yaml)). Build it locally:

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

---

## Quick start

```python
import numpy as np
from threedtiles_writer import MeshData, write_tileset_v1_0, write_tileset_v1_1, ecef_transform, geographic_to_geocentric

# 1. Define one mesh per feature (a tetrahedron here)
vertices = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, 1.0, 0.0],
    [0.5, 0.5, 1.0],
], dtype=np.float64)

faces = np.array([[0,1,2],[0,1,3],[1,2,3],[0,2,3]], dtype=np.uint32)
mesh = MeshData(vertices=vertices, faces=faces, name="building_A")

# 2. Optionally provide per-feature attributes
attributes = {
    "height":  np.array([15.0], dtype=np.float32),
    "name":    ["building_A"],
    "floors":  np.array([4], dtype=np.int32),
}

# 3. Georeferenced placement matrix (Zurich, roughly)
T = ecef_transform(lon_deg=8.55, lat_deg=47.37)

# --- 3D Tiles 1.0 ---
write_tileset_v1_0(mesh, "output/v10", attributes=attributes, transform=T)

# --- 3D Tiles 1.1 ---
write_tileset_v1_1(mesh, "output/v11", attributes=attributes, transform=T)
```

Both calls produce:
```
output/
  v10/
    tileset.json
    tiles/
      tile_0.b3dm
  v11/
    tileset.json
    tiles/
      tile_0.glb
```

---

## Defining meshes

### `MeshData`

The primary input type. One instance = one feature in the tileset.

```python
from threedtiles_writer import MeshData
import numpy as np

mesh = MeshData(
    vertices   = np.array(..., dtype=np.float64),   # (n, 3) local coordinates, z-up
    faces      = np.array(..., dtype=np.uint32),    # (m, 3) triangle indices
    normals    = np.array(..., dtype=np.float32),   # (n, 3) optional; auto-computed if absent
    uvs        = np.array(..., dtype=np.float32),   # (n, 2) optional texture coords
    name       = "my_building",                     # optional label
)
```

Normals can be computed automatically:

```python
mesh_with_normals = mesh.with_normals()   # returns a copy with computed normals
```

### Accepted input types

The writer functions accept any of the following via the `meshes` parameter:

| Type                               | Notes                                          |
| ---------------------------------- | ---------------------------------------------- |
| `MeshData`                         | Direct; returned as-is                         |
| `trimesh.Trimesh`                  | Vertex normals and UVs extracted automatically |
| `(vertices, faces)` tuple          | numpy arrays of shape `(n,3)` and `(m,3)`      |
| `(vertices, faces, normals)` tuple |                                                |
| `list` of any of the above         | One item per feature                           |

```python
import trimesh

# Using trimesh (requires the [trimesh] extra, see Installation)
tm = trimesh.load("building.obj")
write_tileset_v1_1([tm], "output/v11")
```

---

## Metadata / attributes

Pass a **column-oriented dict** — one key per property, one value per feature:

```python
attributes = {
    "height":    np.array([10.0, 20.0, 30.0], dtype=np.float32),  # numeric scalar
    "footprint": np.array([[12,8], [20,15], [9,9]], dtype=np.float32),  # VEC2
    "name":      ["building_A", "building_B", "building_C"],       # string
    "historic":  [True, False, False],                             # boolean
}
```

### Type mapping

| Input                     | 1.0 Batch Table          | 1.1 `EXT_structural_metadata` |
| ------------------------- | ------------------------ | ----------------------------- |
| 1-D `ndarray` (int/float) | binary body (`SCALAR`)   | `SCALAR` column               |
| 2-D `ndarray` (n, 2–4)    | binary body (`VEC2/3/4`) | `VEC2/3/4` column             |
| `list[str]`               | JSON header              | `STRING` column               |
| `list[bool]` / bool array | JSON header              | `BOOLEAN` (packed bits)       |
| mixed Python objects      | JSON header              | **not supported**             |

> **Note:** Mixed or nested Python objects (dicts, lists, etc.) are written
> to the 1.0 Batch Table as raw JSON but will raise an error in the 1.1 writer
> because they cannot be represented in `EXT_structural_metadata`.

### No-data values

If a numeric column uses a no_data_value to mean "no data" (e.g. `-1` for a
missing `egid`), pass it via `no_data` — keyed by attribute name, in the
column's own type — to every writer (`write_tileset_v1_0`,
`write_tileset_v1_1`, `write_tileset_tree`):

```python
attributes = {"egid": np.array([1234, -1, 5678], dtype=np.int32)}

write_tileset_v1_1(mesh, "output/v11", attributes=attributes,
                    no_data={"egid": -1})
```

This only annotates the 1.1 `EXT_structural_metadata` schema (`noData` on
the property) so consumers know how to interpret the no_data_value — it does
not substitute or filter values, and the no_data_value must already be
present in the column data. 3D Tiles 1.0 Batch Tables have no `noData`
concept, so `write_tileset_v1_0` accepts the argument for API symmetry but
ignores it; the no_data_value still round-trips as an ordinary value.

---

## Georeferencing

Use `ecef_transform` to place a local coordinate frame on the WGS-84 ellipsoid:

```python
from threedtiles_writer import ecef_transform

# East-north-up frame at 8.55°E, 47.37°N, sea level
T = ecef_transform(lon_deg=8.55, lat_deg=47.37, height_m=0.0)

write_tileset_v1_1(meshes, "output/", transform=T)
```

The resulting `tile.transform` in `tileset.json` is a 16-element column-major
array that places the local coordinate origin at the given geodetic position
with east/north/up axes pointing in the correct ECEF directions.

**Pass local coordinates** in your meshes — do not pre-transform to ECEF. The
runtime combines the mesh geometry (stored in y-up local coordinates inside the
GLB) with the tile transform to position everything correctly.

### Per-tile recentering

A single root transform places the whole tileset, but every tile's vertices
are still expressed relative to that one origin. Over a large area, tiles far
from it end up with large coordinate values — exactly what the `float32` cast
at write time is sensitive to (see [Precision](#precision-float64-pipeline-float32-at-write-time) below).

`apply_tile_transforms` lets each tile carry its **own** placement transform
instead, so you can recenter its geometry close to zero first:

```python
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
```

Each tile now stores small, precision-safe coordinates around its own local
origin, and its `transform` moves it back to the right place. Because
`apply_tile_transforms` visits every content node directly and assigns its
transform independently, you never have to compute or thread a running
matrix through the whole chain of ancestor nodes yourself — grouping nodes
you leave untouched stay at the identity, and the renderer composes each
tile's transform with its ancestors' (here just the root's ECEF matrix) at
load time. This is what "tile transforms compose down the tree" buys you: a
two-term composition — root, then this one tile — regardless of how many
quadtree/k-d tree levels sit in between.

If you'd rather skip composition altogether, build the tree **without** a
root transform and return absolute ECEF matrices from `transform_fn`
directly (e.g. by combining `ecef_transform` with each node's own centroid) —
every tile's `transform` is then independently correct, with no shared
ancestor to reason about at all.

---

## Coordinate conventions

```
Input meshes (default)        glTF payload           Tileset CRS
    z-up                  →     y-up             →      z-up (ECEF)
(local CAD / GIS)          (stored in B3DM/GLB)    (runtime applies
                                                    y-up → z-up rotation
                                                    + tile.transform)
```

The writers automatically rotate geometry from z-up to y-up when `up_axis="z"`
(the default). Pass `up_axis="y"` if your meshes are already in y-up.

Bounding volumes are always computed in z-up (tileset CRS) **before** the axis
conversion, as required by the spec.

---

## Precision: float64 pipeline, float32 at write time

Vertex/point coordinates (`MeshData.vertices`, `PointCloudData.positions`) are
held as **`float64`** through the entire pipeline — storage, mesh edits,
`bake_transform`, `apply_tile_transforms`, and the z-up/y-up rotation helpers
all preserve full precision. Coordinates are only quantized down to the
glTF/PNTS-mandated **`float32`** once, at the very end, inside each content
writer — so intermediate steps (recentering, repeated per-tile transforms)
never compound rounding error.

That final quantization is still unavoidable: glTF and PNTS both store
positions as `float32`, so a tile whose coordinates are far from its local
origin still loses absolute precision at write time. Every writer checks for
this and emits a `UserWarning` if the cast loses more than a configurable
threshold:

```python
write_tileset_v1_1(mesh, "output/v11")
# UserWarning: output/v11/tiles/tile_0.glb: casting coordinates to float32
# loses up to 0.123 m of precision (threshold 0.001 m). Coordinates this far
# from the origin likely need an additional recentering step (see
# apply_tile_transforms / reduce_tile_coordinates) before writing.
```

Control it with `precision_warning_threshold_m`, accepted by every writer
(`write_tileset_v1_0`, `write_tileset_v1_1`, `write_pointcloud_v1_0`,
`write_pointcloud_v1_1`, `write_tileset_tree`, `write_mesh_tiled`,
`write_pointcloud_tiled`): defaults to `1e-3` (1 mm); pass `None` to disable
the check.

```python
write_tileset_v1_1(mesh, "output/v11", precision_warning_threshold_m=None)
```

---

## Multiple meshes

The flat writers combine **all** input meshes into a single tile — each mesh
becomes one feature (one batch id / feature id):

```python
buildings = [mesh_a, mesh_b, mesh_c, mesh_d, mesh_e]

# All five meshes in one tile, five features:
write_tileset_v1_1(buildings, "output/single")
```

```
output/single/
  tileset.json   (root with one content tile)
  tiles/
    tile_0.glb   (meshes 0–4)
```

To split meshes across **multiple tiles** in a level-of-detail hierarchy, use
[`write_tileset_tree`](#hierarchical-tilesets-lod-trees) instead — it gives you
full control over how nodes are grouped and nested.

---

## Hierarchical tilesets (LOD trees)

The flat writers (`write_tileset_v1_0` / `write_tileset_v1_1`) produce a single
root tile with an optional *flat* list of children. For real level-of-detail
hierarchies — nested tiles whose per-level **geometric error** drives
refinement — use `write_tileset_tree`.

You describe the hierarchy as a dictionary-based tree of `TileNode` dataclasses.
The writer traverses it depth-first and **writes each tile's content file to
disk as the node is visited**, releasing that node's mesh data immediately
afterwards. Only the lightweight tile metadata (bounding box + content URI) is
kept in memory until `tileset.json` is written — so the whole dataset never has
to be resident at once.

```python
import numpy as np
from threedtiles_writer import MeshData, TileNode, write_tileset_tree, ecef_transform

def box(offset: float) -> MeshData:
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                  [0,0,1],[1,0,1],[1,1,1],[0,1,1]], dtype=np.float64) + offset
    f = np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [2,3,7],[2,7,6],[0,3,7],[0,7,4],[1,2,6],[1,6,5]], dtype=np.uint32)
    return MeshData(vertices=v, faces=f)

# Leaves carry the finest geometry (geometric_error = 0).
leaf_a = TileNode.mesh(geometric_error=0.0, meshes=box(0.0),
                       attributes={"name": ["building_A"]})
leaf_b = TileNode.mesh(geometric_error=0.0, meshes=box(10.0),
                       attributes={"name": ["building_B"]})

# A grouping node (no geometry) refines into its children; its bounding volume
# is computed automatically from them.
district = TileNode(geometric_error=20.0, children={"a": leaf_a, "b": leaf_b})

# The root carries the georeferencing transform for the whole tileset.
root = TileNode(
    geometric_error=100.0,
    transform=ecef_transform(lon_deg=8.55, lat_deg=47.37),
    children={"district_1": district},
)

write_tileset_tree(root, "output/tree", version="1.1", overwrite=True)
```

Produces:
```
output/tree/
  tileset.json          (root → district → 2 leaves)
  tiles/
    tile_0.glb          (building_A)
    tile_1.glb          (building_B)
```

### `TileNode`

A node's geometry is a single `content` payload — a `MeshContent` or
`PointCloudContent` (see [`content.py`](src/threedtiles_writer/content.py)) —
or `None` for a pure grouping node. Use the `TileNode.mesh(...)` /
`TileNode.pointcloud(...)` classmethods instead of building `content` by hand:

| Field             | Type                   | Default     | Description                                                                          |
| ----------------- | ---------------------- | ----------- | ------------------------------------------------------------------------------------ |
| `geometric_error` | `float`                | —           | Error if this tile renders instead of refining to children; leaves typically `0.0`   |
| `content`         | `TileContent`          | `None`      | This node's geometry payload; `None` for a grouping node                              |
| `attributes`      | `dict`                 | `None`      | Node-local columns; one value per feature (same rules as the flat writers)           |
| `refine`          | `"REPLACE"` \| `"ADD"` | `"REPLACE"` | Refinement strategy for this tile                                                    |
| `transform`       | `ndarray (4,4)`        | `None`      | Per-node placement matrix in the parent's frame (usually only the root)              |
| `name`            | `str`                  | `None`      | Optional label                                                                        |
| `children`        | `dict[str, TileNode]`  | `{}`        | Child nodes, keyed by an arbitrary id; insertion order preserved                     |

`TileNode.mesh(geometric_error, meshes=None, load=None, ...)` takes eager
`meshes` and/or a lazy `load` callable (see below); `TileNode.pointcloud(geometric_error, pointclouds=None, ...)`
takes point-cloud content. Both accept the same `attributes` / `refine` /
`transform` / `name` / `children` keywords as `TileNode` itself.

A node may carry geometry, act as a pure grouping node (only children), or
both (its own coarse-LOD content **and** finer children). A node with neither
geometry nor children raises `Tiles3dWriterError`.

### Lazy loading for large datasets

When geometry lives on disk or in a database, give `TileNode.mesh` a `load`
callable instead of materialising every mesh up front. The writer evaluates it
exactly once, writes the tile, and drops the result before moving on — keeping
peak memory close to a single tile's geometry:

```python
def load_tile_42():
    verts, faces = read_mesh_from_disk("tile_42.bin")   # only runs when visited
    return MeshData(vertices=verts, faces=faces)

node = TileNode.mesh(geometric_error=0.0, load=load_tile_42)
```

---

## Meshes — spatial tiling

When you have many meshes spread across a large xy area (each mesh = one
feature — buildings, trees, poles, street furniture, or any other object with
a meaningful footprint), `build_mesh_tree` / `write_mesh_tiled` partition them
into a level-of-detail tree, for **both spec versions**. Each mesh is assigned
**whole** to one tile by its footprint centroid — never clipped — so it keeps
its single feature id and metadata row. Overhanging geometry just enlarges that
tile's bounding volume (overlapping tiles are allowed by the spec).

```python
from threedtiles_writer import write_mesh_tiled, ecef_transform

write_mesh_tiled(
    meshes,                          # list[MeshData] — one per feature
    "output/city",
    attributes={"height": heights, "function": functions},  # one value per mesh
    strategy="kdtree",               # "quadtree" | "kdtree"
    version="1.1",                   # or "1.0"
    max_mesh_per_tile=1000,               # leaf budget (mesh count)
    max_size_m=500.0,                     # leaf budget (footprint extent, metres)
    transform=ecef_transform(8.55, 47.37),
)
```

**Strategy:**

|           | `quadtree`                                          | `kdtree`                            |
| --------- | --------------------------------------------------- | ----------------------------------- |
| Split     | 4 equal xy quadrants (occupied only)                | median split of the longer axis → 2 |
| Balances  | area — uniform, addressable tiles                   | mesh **count** per tile             |
| Pick when | density is fairly even / you want addressable tiles | density is uneven or sparse         |

**Leaf budgets:** a node keeps subdividing until it satisfies *every* budget
that's set — whichever is more restrictive for a given region wins:

- `max_mesh_per_tile` (default `1000`) caps mesh **count**.
- `max_size_m` (default `None`, disabled) caps the **spatial extent** (the
  longer xy side of the union of the node's mesh footprints), in metres.
  Mesh count alone can be misleading with uneven density — a handful of
  widely-spaced meshes pass a count check easily but can still produce a
  huge tile — so set `max_size_m` too when your data isn't uniformly dense.

Both budgets are best-effort: a single mesh (or a set of meshes whose
centroids coincide) that can't be split further is still emitted as a leaf
even if it exceeds one or both budgets — meshes are never clipped.

**LOD** is opt-in via `lod=True`: internal nodes then carry the most prominent
meshes (by footprint area) as a coarse `REPLACE` stand-in, replaced by the
full detail on refinement. With `lod=False` (default) internal nodes are pure
grouping nodes and **all geometry lives in the leaves** — a good fit when
meshes are already simple. `lod_keep` caps how many meshes each internal
node keeps (defaults to `max_mesh_per_tile`).

An internal node's own **geometric error** is `node_xy_extent * error_factor`
(default `error_factor=0.5`); raise it to make the viewer switch to full detail
sooner, lower it to hold the coarser representation longer. Leaves always use
`0.0`.

Both `build_mesh_tree` and `write_mesh_tiled` also accept `name`, a label
assigned to the root `TileNode` — it only appears in error messages if a node
ends up with neither geometry nor children, it is not written to the tile
content or `tileset.json`.

Use `build_mesh_tree(...)` instead of `write_mesh_tiled` when you want the
`TileNode` tree to edit (see *Editing the tile tree*) before writing.

---

## Composing tilesets (external index)

`write_external_index` writes a thin root `tileset.json` that references
existing sub-tilesets as external-tileset content — giving several tilesets a
single entry point. Its root bounding volume is the union of the children.

```python
from threedtiles_writer import write_mesh_tiled, write_external_index

write_mesh_tiled(east_buildings, "out/east", version="1.1")
write_mesh_tiled(west_buildings, "out/west", version="1.1")

write_external_index(
    ["out/east/tileset.json", "out/west/tileset.json"],
    "out",
    overwrite=True,
)
```

This is also the building block for **incremental updates** (append new data as
another external child) — a planned extension.

---

## Editing the tile tree

Before writing, you can walk and mutate a `TileNode` tree:

```python
from threedtiles_writer import (
    build_mesh_tree, iter_tile_nodes, apply_to_tiles,
    apply_tile_transforms, bake_transform, write_tileset_tree,
)

root = build_mesh_tree(meshes, strategy="quadtree")

# Set a per-tile transform from a callable (data-carrying tiles only):
apply_tile_transforms(root, lambda node: my_matrix_for(node))

# Or edit geometry / attributes in place with the general visitor:
def edit(node):
    node.content.meshes = [bake_transform(m, M) for m in node.content.meshes]   # move geometry
apply_to_tiles(root, edit)

write_tileset_tree(root, "out/city", version="1.1")
```

- `iter_tile_nodes(root)` — depth-first over every node.
- `apply_to_tiles(root, fn, *, data_only=True)` — call `fn(node)` to mutate
  geometry, attributes, and/or transform. Bounding volumes are recomputed from
  geometry at write time, so edits are reflected automatically.
- `apply_tile_transforms(root, fn)` — convenience: assign `node.transform` from
  `fn(node)`. **Transforms compose down the tree** (a tile's transform is
  relative to its parent), so for independent absolute placement build without a
  root transform.
- `bake_transform(mesh_or_cloud, matrix)` — return a copy with the 4×4 baked
  into positions (and normals via inverse-transpose). Don't both bake a matrix
  **and** set it as a tile transform — it would apply twice.

---

## Point clouds

Point clouds use their own input model, `PointCloudData` (positions, optional
RGB/RGBA colours, normals, and per-cloud attributes), and dedicated writers.
3D Tiles 1.0 emits `.pnts` tiles; 3D Tiles 1.1 emits GLB tiles with a `POINTS`
primitive (`mode = 0`, no index buffer) and the same `EXT_structural_metadata`
used for meshes.

```python
import numpy as np
from threedtiles_writer import PointCloudData, write_pointcloud_v1_1, ecef_transform

positions = (np.random.rand(50_000, 3) * 100).astype(np.float64)
colors    = (np.random.rand(50_000, 3) * 255).astype(np.uint8)   # RGB uint8

cloud = PointCloudData(positions=positions, colors=colors, name="scan")

write_pointcloud_v1_1(
    cloud,
    "output/pc_v11",
    transform=ecef_transform(8.55, 47.37),   # same georeferencing as meshes
)

# 3D Tiles 1.0 (PNTS) instead:
# write_pointcloud_v1_0(cloud, "output/pc_v10")
```

Accepted inputs: a `PointCloudData`, a bare `(n, 3)` positions array, a
`(positions[, colors[, normals]])` tuple, a `trimesh.PointCloud` (with the
`trimesh` extra), or a list of any of these (each list item becomes one feature
with its own metadata row). Point-cloud tiles default to `refine="ADD"`, the
point-cloud LOD convention.

### Octree LOD tiling

Large clouds are partitioned into a spatial **octree** with
`write_pointcloud_tiled` (or `build_pointcloud_octree` if you want the
`TileNode` tree to customise before writing). Each node keeps one representative
point per cell of a per-node grid and pushes the rest to its eight children, so
**every input point lands in exactly one tile** (additive refinement, no
duplication). Geometric error is the grid cell size at each level; leaves use
`0.0`. Tiles are streamed to disk as the octree is traversed, keeping peak
memory close to a single tile.

```python
from threedtiles_writer import write_pointcloud_tiled

points = (np.random.rand(5_000_000, 3) * 1000).astype(np.float64)

write_pointcloud_tiled(
    points,
    "output/pc_tiled",
    version="1.1",
    max_points_per_tile=50_000,   # leaf budget; controls when subdivision stops
    transform=ecef_transform(8.55, 47.37),
)
```

> For plain large-LAS → 1.0 PNTS conversion without integrated metadata,
> py3dtiles' native out-of-core tiler (`py3dtiles convert`) is a faster path.

Both `build_pointcloud_octree` and `write_pointcloud_tiled` also accept `name`
(a label for the root `TileNode`, used only in error messages — not written to
the tile content or `tileset.json`) and `grid_resolution` (cells per axis of
the per-node subsampling grid; defaults to roughly the cube root of
`max_points_per_tile`).

Coordinate convention matches the mesh writers: input positions are in the local
tileset frame and the root `transform` places the whole tileset. Keep local
coordinates reasonably small (the package convention) — positions are held as
`float64` through the tiling pipeline itself, but PNTS/glTF still store them as
`float32`, so a tile far from the local origin will trigger the precision
warning described [above](#precision-float64-pipeline-float32-at-write-time).

---

## 3D Gaussian splatting

3D Gaussian splatting is **not** produced by this package. The 3D Tiles
gaussian-splat representation (the `KHR_gaussian_splatting` glTF extension plus
SPZ compression) is still an evolving, Cesium-driven convention, and a mature
purpose-built converter already targets it. By design, splats are handled by an
external tool rather than reimplemented here.

Recommended tool —
[`3dgs-ply-3dtiles-converter`](https://github.com/WilliamLiu-1997/3DGS-PLY-3DTiles-Converter)
(Node.js, Apache-2.0): converts 3DGS `.ply` → 3D Tiles using
`KHR_gaussian_splatting` + `KHR_gaussian_splatting_compression_spz_2`, declares
top-level `3DTILES_content_gltf` so **CesiumJS** detects the splat content,
builds adaptive k-d-tree LOD with splat simplification, and supports
georeferencing.

```bash
npm install -g 3dgs-ply-3dtiles-converter

# Basic conversion
3dgs-ply-3dtiles-converter scene.ply output_tiles

# Georeferenced placement — conceptually the same as this package's
# ecef_transform(lon, lat, height):
3dgs-ply-3dtiles-converter --coordinate "[47.37,8.55,400]" scene.ply output_tiles
#   or a direct 4x4 placement matrix:
3dgs-ply-3dtiles-converter --transform "<16 comma-separated values>" scene.ply output_tiles
```

The resulting `tileset.json` can be served alongside tilesets produced by this
package and viewed in the same CesiumJS scene.

---

## API reference

### `write_tileset_v1_0`

```
write_tileset_v1_0(meshes, output_dir, attributes=None, *, transform=None,
                   up_axis="z", geometric_error=100.0, refine="REPLACE",
                   overwrite=False, no_data=None,
                   precision_warning_threshold_m=1e-3)
```

Write a **3D Tiles 1.0** tileset (B3DM + Batch Table). All meshes go into a
single tile.

| Parameter                        | Type                                  | Default     | Description                                   |
| --------------------------------- | ------------------------------------- | ----------- | --------------------------------------------- |
| `meshes`                          | `MeshData` / list / tuple / `Trimesh` | —           | One or more meshes; each is one feature       |
| `output_dir`                      | `str` or `Path`                       | —           | Output directory (created if absent)          |
| `attributes`                      | `dict`                                | `None`      | Column-oriented metadata; one row per mesh    |
| `transform`                       | `ndarray (4,4)`                       | `None`      | Column-major ECEF placement matrix            |
| `up_axis`                         | `"z"` \| `"y"`                        | `"z"`       | Input coordinate convention                   |
| `geometric_error`                 | `float`                               | `100.0`     | Geometric error in metres                     |
| `refine`                          | `"REPLACE"` \| `"ADD"`                | `"REPLACE"` | Tile refinement strategy                      |
| `overwrite`                       | `bool`                                | `False`     | Delete existing `tileset.json` before writing |
| `no_data`                         | `dict[str, int \| float]`             | `None`      | Per-column no_data_value; accepted for API symmetry but ignored — see [No-data values](#no-data-values) |
| `precision_warning_threshold_m`   | `float \| None`                       | `1e-3`      | Warn if quantizing vertices to `float32` at write time loses more than this many metres; `None` disables — see [Precision](#precision-float64-pipeline-float32-at-write-time) |

Returns: `py3dtiles.tileset.TileSet`

---

### `write_tileset_v1_1`

```
write_tileset_v1_1(meshes, output_dir, attributes=None, *, transform=None,
                   up_axis="z", geometric_error=100.0, refine="REPLACE",
                   binary=True, overwrite=False, no_data=None,
                   precision_warning_threshold_m=1e-3)
```

Write a **3D Tiles 1.1** tileset (GLB + `EXT_mesh_features` /
`EXT_structural_metadata`).

Same signature as `write_tileset_v1_0` (plus `binary`, `precision_warning_threshold_m`
as documented there). Mixed/nested-object attribute columns are not supported
in 1.1 (use explicit `list[str]`, `list[bool]`, or numpy arrays instead).
Unlike `write_tileset_v1_0`, `no_data` is written to each property's schema
entry as `noData` — see [No-data values](#no-data-values).

---

### `write_tileset_tree`

```
write_tileset_tree(root, output_dir, *, version="1.1", up_axis="z",
                   binary=True, overwrite=False, no_data=None,
                   precision_warning_threshold_m=1e-3)
```

Write a **hierarchical** tileset from a tree of `TileNode` objects, streaming
each tile's content to disk during traversal.

| Parameter    | Type                      | Default | Description                                                                        |
| ------------ | ------------------------- | ------- | ---------------------------------------------------------------------------------- |
| `root`       | `TileNode`                | —       | Root of the input tree; its `geometric_error` is also the tileset-level error      |
| `output_dir` | `str` or `Path`           | —       | Output directory (created if absent)                                               |
| `version`    | `"1.0"` \| `"1.1"`        | `"1.1"` | `"1.1"` → GLB tiles; `"1.0"` → B3DM tiles                                          |
| `up_axis`    | `"z"` \| `"y"`            | `"z"`   | Input coordinate convention                                                        |
| `binary`     | `bool`                    | `True`  | `version="1.1"` only: `True` → `.glb`, `False` → `.gltf` + `.bin`. Ignored for 1.0 |
| `overwrite`  | `bool`                    | `False` | Delete existing `tileset.json` before writing                                      |
| `no_data`    | `dict[str, int \| float]` | `None`  | Per-column no_data_value, applied to every node's `attributes` — see [No-data values](#no-data-values) |
| `precision_warning_threshold_m` | `float \| None` | `1e-3` | Warn if quantizing a tile's coordinates to `float32` at write time loses more than this many metres; `None` disables — see [Precision](#precision-float64-pipeline-float32-at-write-time); forwarded to every node's content writer |

Returns: `py3dtiles.tileset.TileSet`. See the
[Hierarchical tilesets](#hierarchical-tilesets-lod-trees) section for `TileNode`
fields and examples.

---

### `MeshData`

```python
@dataclass
class MeshData:
    vertices:    ndarray  # (n, 3) float64, z-up local coordinates
    faces:       ndarray  # (m, 3) uint32
    normals:     ndarray | None  # (n, 3) float32
    uvs:         ndarray | None  # (n, 2) float32
    material:    pygltflib.Material | None
    texture_uri: str | None
    name:        str | None
```

`vertices` is coerced to `float64` on construction (any float dtype is
accepted); see [Precision](#precision-float64-pipeline-float32-at-write-time)
for why it stays `float64` through the pipeline and is only cast to `float32`
at write time. `normals`/`uvs` stay `float32` since they don't need the extra
range.

Methods:
- `mesh.compute_normals()` → `ndarray (n, 3)` — area-weighted smooth normals
- `mesh.with_normals()` → `MeshData` — copy with normals guaranteed to be set

---

### `geographic_to_geocentric`

```
geographic_to_geocentric(lat_deg, lon_deg, height_m=0.0) → ndarray
```

Convert geodetic (WGS-84) coordinates to ECEF Cartesian.  Fully vectorised:
accepts scalars or numpy arrays of any broadcastable shape.  The last axis of
the output contains ``[X, Y, Z]``:

* scalar inputs → shape ``(3,)``
* 1-D inputs of length *n* → shape ``(n, 3)``

```python
from threedtiles_writer import geographic_to_geocentric
import numpy as np

# Single point
p = geographic_to_geocentric(47.37, 8.55)          # (3,) float64

# Batch of points (e.g. a GPS track)
lats = np.array([47.37, 47.38, 47.39])
lons = np.array([ 8.55,  8.56,  8.57])
pts  = geographic_to_geocentric(lats, lons)         # (3, 3)
```

---

### `ecef_transform`

```
ecef_transform(lon_deg, lat_deg, height_m=0.0) → ndarray (4, 4)
```

Build a column-major 4×4 ECEF placement matrix for a local east-north-up frame
at the given geodetic position.  The translation column is computed via
`geographic_to_geocentric`.  Uses closed-form WGS-84 formulas; no external dependencies
needed.

---

### `as_mesh_data`

```
as_mesh_data(obj) → MeshData
```

Convert a `trimesh.Trimesh`, `(vertices, faces)` tuple, or `MeshData` to
`MeshData`.

---

### Exceptions

| Exception                       | Raised when                                        |
| ------------------------------- | -------------------------------------------------- |
| `Tiles3dWriterError`            | Base class for all package errors                  |
| `InvalidMeshError`              | Wrong array shapes (vertices, faces, normals, uvs) |
| `InvalidAttributesError`        | Attribute column has wrong number of values        |
| `UnsupportedAttributeTypeError` | Numeric array with > 4 columns                     |

---

## 3D Tiles spec compliance notes

- **Asset version**: `"1.0"` or `"1.1"` in `tileset.json` → `asset.version`.
- **Bounding volumes**: always axis-aligned boxes in tileset CRS (z-up).
- **Tile transform**: column-major 4×4, encodes local ENU frame in ECEF.
  `CESIUM_RTC` is not used.
- **y-up / z-up**: glTF content is stored in y-up per the glTF 2.0 spec; the
  runtime applies the y-up → z-up correction at render time.
- **Metadata extensions** (1.1): both extensions are in `extensionsUsed` but
  not `extensionsRequired` — renderers without metadata support still display
  the geometry.
- **LOD hierarchies**: explicit (non-implicit) tile trees with per-level
  geometric error are supported via `write_tileset_tree`.
- **Out of scope for v0.1**: implicit tiling, multiple contents per tile,
  tileset-level metadata/groups, i3dm/pnts/cmpt, Draco / meshopt compression.

---

## Development

```bash
git clone https://github.com/FHNW-IGEO/threedtiles_writer.git
cd threedtiles_writer
pip install -e ".[dev]"
pytest
```

For conformance testing, install the [3d-tiles-validator](https://github.com/CesiumGS/3d-tiles-validator) (Node.js) and run it on your output:

```bash
npx 3d-tiles-validator --tilesetFile output/v10/tileset.json
npx 3d-tiles-validator --tilesetFile output/v11/tileset.json
```

---

## Development and use of AI

This package was developed with the assistance of Claude (Anthropic), used for
writing and reviewing code, tests and documentation. The author reviewed all
changes and is responsible for the design, validation and release.

---

## License

[MIT](LICENSE)
