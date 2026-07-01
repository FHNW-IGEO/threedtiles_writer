# Implementation Plan — Point Clouds & Gaussian Splatting

This document records the agreed direction for extending `threedtiles_writer`
beyond triangle meshes to **point clouds** (built natively in Python) and
**3D Gaussian splatting** (delegated to an external tool, documented only).

## Guiding decisions

- **Point clouds:** built natively in Python, for both 3D Tiles 1.0 (PNTS) and
  1.1 (glTF `POINTS` primitive).
- **Gaussian splatting:** *not* reimplemented. Produced by the external Node
  tool [`3dgs-ply-3dtiles-converter`](https://github.com/WilliamLiu-1997/3DGS-PLY-3DTiles-Converter)
  (npm, Apache-2.0), which already targets `KHR_gaussian_splatting` + SPZ
  compression and is CesiumJS-compatible. Documented as a standalone workflow.

## Design principle

Mirror the existing mesh pipeline rather than overloading `MeshData` (which is
triangle-centric and *requires* a `faces` array). Points get their own input
model and content writers, reusing the shared infrastructure:
`compute_bounding_box`, `build_tileset`, `rotate_zup_to_yup`, the
`metadata_gltf` buffer/accessor helpers, and the `tree.py` traversal.

Tiling stays **separate from writing**: an octree builder produces a `TileNode`
tree that the existing `write_tileset_tree` serializes.

---

## Part 0 — Shared refactors

1. Extract `_build_batch_table` from `writer_v10.py` into `batch_table_utils.py`
   so PNTS and B3DM share it.
2. Add `InvalidPointCloudError` to `exceptions.py`; export via `__init__.py`.
3. Add optional extras to `pyproject.toml`: `laspy`, `plyfile` for ingestion.

## Part A — Point cloud model & content writers

- `pointcloud.py`: `PointCloudData` dataclass (positions `(n,3)`, optional
  colors `(n,3|4)` uint8, normals, per-point/per-cloud attributes, name) +
  `as_pointcloud_data` / `normalize_pointcloud_input` adapters.
- `tiling.py`: `concat_pointclouds` (no index rebasing; assigns per-cloud
  feature IDs).
- `writer_pnts.py`: `write_pnts_content` (native `Pnts.from_features`, batch
  table, `RTC_CENTER`) + public `write_pointcloud_v1_0`.
- `writer_points_glb.py`: hand-built `POINTS` primitive (`mode=0`, no indices),
  reusing `metadata_gltf` helpers + `inject_metadata` for per-point metadata +
  public `write_pointcloud_v1_1`.

## Part B — Spatial tiling (octree LOD)

`tiling_pointcloud.py`: `build_pointcloud_octree(cloud, *, max_points_per_tile=50_000,
max_depth=None, grid_resolution=128, transform=None) -> TileNode`.

- **Structure:** cubic global AABB, recursive 8-way split; stop when point
  count `<= max_points_per_tile` or `max_depth` reached.
- **LOD = grid subsampling, ADD refinement.** At each node, overlay a
  `grid_resolution**3` grid; keep one representative point per occupied cell at
  this node, push the rest to children. Each point lands in exactly one tile
  (partitioned, no duplication) -> clean `ADD` semantics.
- **Geometric error:** `root_extent / (grid_resolution * 2**level)`, halving
  per level; leaves `0.0`.
- **Precision:** store node positions relative to node center; carry the
  absolute offset in `TileNode.transform` (1.1) or `RTC_CENTER` (1.0 PNTS).
- **Memory:** populate nodes via the lazy `TileNode.load` callable so each
  subsample is materialized only when written and released immediately.
- Octree default; k-d tree variant possible later for non-uniform density.

`tree.py` integration: `TileNode` carries point-cloud content; `_write_content`
dispatch + `_content_extension` (`.pnts`) extended. `write_pointcloud_tiled`
convenience entry point = `build_pointcloud_octree` -> `write_tileset_tree`.

Documented shortcut: py3dtiles native `py3dtiles convert` for plain
large-LAS -> 1.0 PNTS without integrated metadata.

## Part C — Gaussian splatting (docs only)

README section: install/usage of `3dgs-ply-3dtiles-converter`,
`--coordinate` / `--transform` georeferencing (relate to `ecef_transform`),
and a statement that splats are produced by an external Node tool by design.

## Part D — Public API & tests

- Export: `PointCloudData`, `as_pointcloud_data`, `normalize_pointcloud_input`,
  `write_pointcloud_v1_0`, `write_pointcloud_v1_1`, `build_pointcloud_octree`,
  `write_pointcloud_tiled`, `InvalidPointCloudError`.
- Tests mirroring `test_writer_v11.py`: model/adapters, PNTS writer, glTF POINTS
  writer, octree partitioning invariants (every input point appears exactly
  once; geometric error decreases with depth; bbox correctness).

## File summary

| File | New / change | Purpose |
|---|---|---|
| `batch_table_utils.py` | new | Shared batch-table builder |
| `pointcloud.py` | new | `PointCloudData` + adapters |
| `tiling.py` | change | `concat_pointclouds` |
| `tiling_pointcloud.py` | new | `build_pointcloud_octree` |
| `writer_pnts.py` | new | 1.0 PNTS + `write_pointcloud_v1_0` |
| `writer_points_glb.py` | new | 1.1 glTF POINTS + `write_pointcloud_v1_1` |
| `tree.py` | change | Point-cloud dispatch, `write_pointcloud_tiled` |
| `exceptions.py` / `__init__.py` | change | `InvalidPointCloudError`, exports |
| `pyproject.toml` | change | `laspy` / `plyfile` extras |
| `tests/*`, `conftest.py` | new | Coverage mirroring mesh tests |
| `README` | change | Splat workflow (Part C) |

## Sequencing

Part 0 refactors -> `PointCloudData` + adapters -> PNTS writer (1.0) -> glTF
POINTS writer (1.1) -> octree builder + tree integration ->
`write_pointcloud_tiled` + tests -> splat README section.
