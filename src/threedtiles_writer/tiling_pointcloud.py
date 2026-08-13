"""Octree level-of-detail tiling for point clouds.

Large point clouds cannot be served as a single tile.  This module partitions a
:class:`~threedtiles_writer.PointCloudData` into a spatial **octree** of
:class:`~threedtiles_writer.TileNode` objects suitable for
:func:`~threedtiles_writer.write_tileset_tree`.

LOD strategy — grid subsampling with ``ADD`` refinement
-------------------------------------------------------
At every node a regular ``grid_resolution**3`` grid is laid over the node's
extent.  One representative point per occupied cell is **kept at this node**; the
remaining points are pushed down into the eight child octants and the process
repeats.  Consequently:

* every input point appears in **exactly one** tile (partitioned, no
  duplication),
* each level holds a spatially uniform sample of its region, and
* refinement is **additive** (``refine="ADD"``): a child's points *add* detail
  on top of the parent rather than replacing it.

Geometric error at a node is the grid cell size at that level
(``node_extent / grid_resolution``), so a renderer refines exactly when points
would begin to visibly separate.  Leaf nodes use a geometric error of ``0.0``.

Coordinates follow the package convention: input positions are in the local
tileset frame and a single ``transform`` on the root places the whole tileset
(e.g. an ECEF matrix from :func:`~threedtiles_writer.ecef_transform`).
"""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

from pathlib import Path
from typing import Literal

from py3dtiles.tileset import TileSet

from .pointcloud import PointCloudData, PointCloudLike, normalize_pointcloud_input
from .tiling import DEFAULT_PRECISION_WARNING_THRESHOLD_M, BoundingVolumeFn
from .tree import TileNode, write_tileset_tree


def _merge_clouds(clouds: list[PointCloudData]) -> PointCloudData:
    """Merge a list of point clouds into one for octree tiling.

    Colours / normals are kept only when every cloud provides them.
    """
    if len(clouds) == 1:
        return clouds[0]
    positions = np.vstack([c.positions for c in clouds]).astype(np.float64)
    colors = None
    if all(c.colors is not None for c in clouds):
        width = 4 if any(c.colors.shape[1] == 4 for c in clouds) else 3
        parts = []
        for c in clouds:
            col = c.colors
            if width == 4 and col.shape[1] == 3:
                col = np.hstack([col, np.full((len(col), 1), 255, dtype=np.uint8)])
            parts.append(col)
        colors = np.vstack(parts).astype(np.uint8)
    normals = None
    if all(c.normals is not None for c in clouds):
        normals = np.vstack([c.normals for c in clouds]).astype(np.float32)
    return PointCloudData(positions=positions, colors=colors, normals=normals)


def _grid_subsample(
    positions: npt.NDArray[np.floating],
    indices: npt.NDArray[np.int64],
    bmin: npt.NDArray[np.float64],
    bmax: npt.NDArray[np.float64],
    grid_resolution: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Split ``indices`` into (kept-at-node, push-to-children) by grid occupancy.

    One point per occupied grid cell is kept; the rest are returned for
    recursion into child octants.
    """
    pts = positions[indices]
    extent = (bmax - bmin).astype(np.float64)
    extent[extent == 0] = 1.0
    cell = ((pts - bmin) / extent * grid_resolution).astype(np.int64)
    cell = np.clip(cell, 0, grid_resolution - 1)
    flat = (cell[:, 0] * grid_resolution + cell[:, 1]) * grid_resolution + cell[:, 2]

    order = np.argsort(flat, kind="stable")
    sorted_flat = flat[order]
    first = np.empty(len(sorted_flat), dtype=bool)
    first[0] = True
    first[1:] = sorted_flat[1:] != sorted_flat[:-1]

    kept = indices[order[first]]
    remaining = indices[order[~first]]
    return kept, remaining


def _subset(cloud: PointCloudData, indices: npt.NDArray[np.int64]) -> PointCloudData:
    """Build a :class:`PointCloudData` from a subset of ``cloud``'s points."""
    return PointCloudData(
        positions=cloud.positions[indices],
        colors=cloud.colors[indices] if cloud.colors is not None else None,
        normals=cloud.normals[indices] if cloud.normals is not None else None,
    )


def build_pointcloud_octree(
    cloud: PointCloudLike,
    *,
    max_points_per_tile: int = 50_000,
    max_depth: int | None = None,
    grid_resolution: int | None = None,
    transform: np.ndarray | None = None,
    name: str | None = None,
) -> TileNode:
    """Partition a point cloud into an octree of :class:`~threedtiles_writer.TileNode`.

    The returned root can be passed straight to
    :func:`~threedtiles_writer.write_tileset_tree`, or use the convenience wrapper
    :func:`~threedtiles_writer.write_pointcloud_tiled`.

    Parameters
    ----------
    cloud : PointCloudData or tuple or list
        The cloud to tile.  A list of clouds is merged into one (per-point
        metadata is not preserved through tiling in this version).
    max_points_per_tile : int, optional
        A node stops subdividing once it owns at most this many points
        (default ``50_000``).
    max_depth : int, optional
        Hard cap on octree depth.  ``None`` (default) means subdivide until the
        point budget is met.
    grid_resolution : int, optional
        Cells per axis of the per-node subsampling grid.  ``None`` (default)
        derives a value from ``max_points_per_tile`` (≈ its cube root) so the
        per-tile sample size stays near the budget.
    transform : numpy.ndarray, optional
        4×4 column-major placement matrix applied to the root tile (e.g. an
        ECEF matrix from :func:`~threedtiles_writer.ecef_transform`).
    name : str, optional
        Name assigned to the root node.

    Returns
    -------
    TileNode
        Root of the octree, with ``refine="ADD"`` throughout.

    Raises
    ------
    InvalidPointCloudError
        If ``cloud`` cannot be converted to a :class:`PointCloudData`.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import build_pointcloud_octree, write_tileset_tree
    >>> pts = np.random.rand(500_000, 3).astype(np.float64) * 100
    >>> root = build_pointcloud_octree(pts, max_points_per_tile=20_000)
    >>> ts = write_tileset_tree(root, "out/pc_tiled", version="1.1")
    """
    merged = _merge_clouds(normalize_pointcloud_input(cloud))
    positions = merged.positions

    if grid_resolution is None:
        grid_resolution = max(16, int(round(max_points_per_tile ** (1.0 / 3.0))))

    # Cubic root bounds so octant splits stay isotropic.
    mn = positions.min(axis=0).astype(np.float64)
    mx = positions.max(axis=0).astype(np.float64)
    center = (mn + mx) / 2.0
    half = float((mx - mn).max()) / 2.0
    half = half if half > 0 else 1.0
    root_min = center - half
    root_max = center + half
    root_extent = 2.0 * half

    counter = {"n": 0}

    def _build(indices: npt.NDArray[np.int64], bmin, bmax, level: int) -> TileNode:
        """Recursively build the octree subtree for the points in ``indices``."""
        node_extent = float((bmax - bmin).max())
        n = len(indices)

        # Leaf: within budget or depth cap, or nothing left to push down.
        if n <= max_points_per_tile or (max_depth is not None and level >= max_depth):
            return TileNode.pointcloud(
                geometric_error=0.0,
                pointclouds=_subset(merged, indices),
                refine="ADD",
            )

        kept, remaining = _grid_subsample(
            positions, indices, bmin, bmax, grid_resolution
        )

        # Degenerate grid (every point already isolated): treat as a leaf.
        if len(remaining) == 0:
            return TileNode.pointcloud(
                geometric_error=0.0,
                pointclouds=_subset(merged, indices),
                refine="ADD",
            )

        node = TileNode.pointcloud(
            geometric_error=node_extent / grid_resolution,
            pointclouds=_subset(merged, kept),
            refine="ADD",
        )

        center_b = (bmin + bmax) / 2.0
        rem_pts = positions[remaining]
        # Octant index per remaining point (bit per axis).
        octant = (
            (rem_pts[:, 0] >= center_b[0]).astype(np.int64)
            | ((rem_pts[:, 1] >= center_b[1]).astype(np.int64) << 1)
            | ((rem_pts[:, 2] >= center_b[2]).astype(np.int64) << 2)
        )
        for oct_id in range(8):
            sel = remaining[octant == oct_id]
            if len(sel) == 0:
                continue
            cmin = np.where(
                [(oct_id >> b) & 1 for b in range(3)], center_b, bmin
            ).astype(np.float64)
            cmax = np.where(
                [(oct_id >> b) & 1 for b in range(3)], bmax, center_b
            ).astype(np.float64)
            node.children[f"o{oct_id}"] = _build(sel, cmin, cmax, level + 1)

        return node

    root = _build(np.arange(len(positions), dtype=np.int64), root_min, root_max, 0)
    if transform is not None:
        root.transform = transform
    if name is not None:
        root.name = name
    return root


def write_pointcloud_tiled(
    cloud: PointCloudLike,
    output_dir: Path | str,
    *,
    version: Literal["1.0", "1.1"] = "1.1",
    max_points_per_tile: int = 50_000,
    max_depth: int | None = None,
    grid_resolution: int | None = None,
    transform: np.ndarray | None = None,
    name: str | None = None,
    up_axis: Literal["z", "y"] = "z",
    binary: bool = True,
    overwrite: bool = False,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> TileSet:
    """Build an octree LOD tileset from a point cloud in one call.

    Convenience wrapper around :func:`build_pointcloud_octree` +
    :func:`~threedtiles_writer.write_tileset_tree`.  Each octree node is streamed to
    disk as it is visited, so peak memory stays close to a single tile.

    Parameters
    ----------
    cloud : PointCloudData or tuple or list
        The cloud to tile (see :func:`build_pointcloud_octree`).
    output_dir : str or Path
        Directory to receive ``tileset.json`` and ``tiles/``; created if missing.
    version : {"1.0", "1.1"}, optional
        ``"1.1"`` (default) writes glTF ``POINTS`` tiles; ``"1.0"`` writes PNTS.
    max_points_per_tile, max_depth, grid_resolution : optional
        Octree controls; see :func:`build_pointcloud_octree`.
    transform : numpy.ndarray, optional
        4×4 column-major placement matrix applied to the root tile.
    name : str, optional
        Name assigned to the root node; see :func:`build_pointcloud_octree`.
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input points.
    binary : bool, optional
        For ``version="1.1"`` only: ``True`` (default) writes ``.glb``.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` is replaced.
    precision_warning_threshold_m : float, optional
        Warn if quantizing a tile's positions to the glTF/PNTS float32 storage
        format loses more than this many metres of precision (default 1 mm).
        Pass ``None`` to disable the check. See
        :func:`~threedtiles_writer.tiling.to_float32_checked`.
    bounding_volume_fn : callable, optional
        Strategy used to compute every tile's bounding volume from its z-up
        positions. Defaults to
        :func:`~threedtiles_writer.tiling.compute_bounding_box` (AABB); pass
        :func:`~threedtiles_writer.tiling.compute_oriented_bounding_box` for a
        tighter, rotated box.

    Returns
    -------
    py3dtiles.tileset.TileSet
        The assembled tileset (already written to disk).

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import write_pointcloud_tiled
    >>> pts = (np.random.rand(1_000_000, 3) * 100).astype(np.float64)
    >>> write_pointcloud_tiled(pts, "out/pc", version="1.1", max_points_per_tile=30_000)
    """
    root = build_pointcloud_octree(
        cloud,
        max_points_per_tile=max_points_per_tile,
        max_depth=max_depth,
        grid_resolution=grid_resolution,
        transform=transform,
        name=name,
    )
    return write_tileset_tree(
        root,
        output_dir,
        version=version,
        up_axis=up_axis,
        binary=binary,
        overwrite=overwrite,
        precision_warning_threshold_m=precision_warning_threshold_m,
        bounding_volume_fn=bounding_volume_fn,
    )
