"""Spatial tiling for meshes: count-balanced quadtree / k-d tree.

Each input mesh is treated as **one mesh = one feature**.  The tiler
partitions meshes in the xy-plane (data is near-2.5D — each mesh has a
meaningful xy footprint, e.g. a building, tree, pole, or piece of street
furniture) into a :class:`~threedtiles_writer.TileNode` tree for
:func:`~threedtiles_writer.write_tileset_tree`, working for both 3D Tiles 1.0
(B3DM) and 1.1 (GLB).

Assignment is by **footprint centroid** — each mesh lands in exactly one
leaf and is never clipped, so it keeps its single feature id and metadata row.
Geometry that overhangs a tile boundary simply enlarges that tile's bounding
volume (overlapping tiles are permitted by the 3D Tiles spec).

Two partition strategies share all other logic:

* ``"quadtree"`` — fixed xy cell split into 4 equal quadrants (occupied ones
  only).  Uniform, addressable tiles.
* ``"kdtree"`` — median split of the node's centroids along its longer axis
  into 2 children.  Balances mesh *count* per tile; better for uneven or
  sparse density.

A node keeps subdividing until it satisfies every leaf budget that's set:
``max_mesh_per_tile`` caps mesh count, and the optional ``max_size_m``
additionally caps a node's xy footprint extent — useful when density is
uneven, since count alone can let a few widely-spaced meshes produce a
very large tile.  Whichever budget is more restrictive for a given region
wins; both are best-effort (a node that can't be split further is still
emitted as a leaf even if it exceeds one).

Level-of-detail is opt-in (``lod=True``): internal nodes then carry the most
prominent meshes (by footprint area) as a coarse ``REPLACE`` representation.
With ``lod=False`` (default) internal nodes are pure grouping nodes and **all
geometry lives in the leaves**.  An internal node's own geometric error is
``node_xy_extent * error_factor``; leaves always use ``0.0``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np
import numpy.typing as npt

from py3dtiles.tileset import TileSet

from .mesh import MeshData, MeshLike, normalize_mesh_input
from .tiling import DEFAULT_PRECISION_WARNING_THRESHOLD_M, BoundingVolumeFn
from .tree import TileNode, write_tileset_tree

Strategy = Literal["quadtree", "kdtree"]

# A split function maps (indices, centroids_xy, bmin, bmax) to a list of child
# groups: (child_indices, child_bmin, child_bmax).
_Group = tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]


def _slice_attributes(
    attributes: Mapping[str, Any] | None,
    indices: npt.NDArray[np.int64],
) -> dict[str, Any] | None:
    """Slice each attribute column to a node's mesh indices.

    Parameters
    ----------
    attributes : Mapping[str, array-like] or None
        The full per-mesh attribute columns (length ``n``).
    indices : numpy.ndarray
        Global mesh indices selected for one node.

    Returns
    -------
    dict or None
        A new dict with each column reduced to ``indices``, or ``None`` when
        ``attributes`` is empty / ``None``.
    """
    if not attributes:
        return None
    out: dict[str, Any] = {}
    for name, values in attributes.items():
        if isinstance(values, np.ndarray):
            out[name] = values[indices]
        else:
            out[name] = [values[i] for i in indices]
    return out


def _split_quadtree(
    indices: npt.NDArray[np.int64],
    centroids: npt.NDArray[np.float64],
    bmin: npt.NDArray[np.float64],
    bmax: npt.NDArray[np.float64],
) -> list[_Group]:
    """Split a node's meshes into up to four equal xy quadrants.

    Meshes are grouped by which quadrant their centroid falls in; empty
    quadrants are omitted.

    Parameters
    ----------
    indices : numpy.ndarray
        Global mesh indices owned by this node.
    centroids : numpy.ndarray
        Shape ``(n, 2)``, all mesh footprint centroids (indexed globally).
    bmin, bmax : numpy.ndarray
        Shape ``(2,)``, the node's xy cell bounds.

    Returns
    -------
    list of tuple
        Up to four ``(child_indices, child_bmin, child_bmax)`` groups, one per
        occupied quadrant.
    """
    center = (bmin + bmax) / 2.0
    pts = centroids[indices]
    quad = (pts[:, 0] >= center[0]).astype(np.int64) | (
        (pts[:, 1] >= center[1]).astype(np.int64) << 1
    )
    groups: list[_Group] = []
    for q in range(4):
        sel = indices[quad == q]
        if len(sel) == 0:
            continue
        qx, qy = q & 1, (q >> 1) & 1
        cbmin = np.array(
            [center[0] if qx else bmin[0], center[1] if qy else bmin[1]]
        )
        cbmax = np.array(
            [bmax[0] if qx else center[0], bmax[1] if qy else center[1]]
        )
        groups.append((sel, cbmin, cbmax))
    return groups


def _split_kdtree(
    indices: npt.NDArray[np.int64],
    centroids: npt.NDArray[np.float64],
    bmin: npt.NDArray[np.float64],
    bmax: npt.NDArray[np.float64],
) -> list[_Group]:
    """Median-split a node's meshes into two count-balanced halves.

    The split axis is the longer of the two centroid spans; the fallback tries
    the other axis.  Child bounds are the tight xy AABB of each half's
    centroids.

    Parameters
    ----------
    indices : numpy.ndarray
        Global mesh indices owned by this node.
    centroids : numpy.ndarray
        Shape ``(n, 2)``, all mesh footprint centroids (indexed globally).
    bmin, bmax : numpy.ndarray
        Shape ``(2,)``, the node's incoming xy bounds (used only for the
        no-split fallback).

    Returns
    -------
    list of tuple
        Two ``(child_indices, child_bmin, child_bmax)`` groups, or a single
        group equal to the input when no split is possible (e.g. all centroids
        coincident) — signalling the caller to make a leaf.
    """
    pts = centroids[indices]
    span = pts.max(axis=0) - pts.min(axis=0)

    for axis in (int(np.argmax(span)), int(np.argmin(span))):
        order = indices[np.argsort(pts[:, axis], kind="stable")]
        mid = len(order) // 2
        left, right = order[:mid], order[mid:]
        if len(left) > 0 and len(right) > 0:
            groups: list[_Group] = []
            for sel in (left, right):
                cp = centroids[sel]
                groups.append((sel, cp.min(axis=0), cp.max(axis=0)))
            return groups

    # Could not split (e.g. all centroids coincident) -> single group -> leaf.
    return [(indices, bmin, bmax)]


_SPLITTERS = {
    "quadtree": _split_quadtree,
    "kdtree": _split_kdtree,
}


def _bounding_quadrat(
    mn: npt.NDArray[np.float64], mx: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return a square xy region centred on ``[mn, mx]``, sized to its longer axis.

    For splitters whose split boundary is the *centre* of the cell (e.g.
    ``_split_quadtree``'s four quadrants), a square keeps children isotropic
    instead of drifting towards thin slivers when the data's aspect ratio is
    far from 1:1.

    Parameters
    ----------
    mn, mx : numpy.ndarray
        Shape ``(2,)``, the tight xy AABB of all centroids.

    Returns
    -------
    tuple of numpy.ndarray
        ``(root_min, root_max)``, each shape ``(2,)``.
    """
    center = (mn + mx) / 2.0
    half = float((mx - mn).max()) / 2.0
    half = half if half > 0 else 1.0
    return center - half, center + half


def _bounding_rectangle(
    mn: npt.NDArray[np.float64], mx: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the tight xy AABB ``[mn, mx]`` unchanged.

    Suited to splitters that recompute each child's bounds from its own
    centroids rather than relying on the parent cell's centre (e.g.
    ``_split_kdtree``'s median splits), where padding the root out to a
    square would only misrepresent its extent.

    Parameters
    ----------
    mn, mx : numpy.ndarray
        Shape ``(2,)``, the tight xy AABB of all centroids.

    Returns
    -------
    tuple of numpy.ndarray
        ``(root_min, root_max)`` -- ``mn`` and ``mx`` themselves.
    """
    return mn, mx




def build_mesh_tree(
    meshes: MeshLike | list[MeshLike],
    attributes: Mapping[str, Any] | None = None,
    *,
    strategy: Strategy = "quadtree",
    max_mesh_per_tile: int = 1000,
    max_size_m: float | None = None,
    max_depth: int | None = None,
    lod: bool = False,
    lod_keep: int | None = None,
    error_factor: float = 0.5,
    transform: np.ndarray | None = None,
    name: str | None = None,
) -> TileNode:
    """Partition meshes into a quadtree / k-d tree of :class:`~threedtiles_writer.TileNode`.

    The returned root can be passed to :func:`~threedtiles_writer.write_tileset_tree`,
    or use :func:`write_mesh_tiled` to build and write in one call.

    Parameters
    ----------
    meshes : list of MeshData / trimesh / tuples
        The meshes to tile — each is one feature (a building, tree, pole, or
        any other object with a meaningful xy footprint).  Accepts anything
        :func:`~threedtiles_writer.normalize_mesh_input` understands.
    attributes : Mapping[str, array-like], optional
        Per-mesh attribute columns, each of length ``len(meshes)``.  Columns
        are sliced to each tile's meshes.
    strategy : {"quadtree", "kdtree"}, optional
        Partition strategy.  ``"quadtree"`` (default) splits area uniformly;
        ``"kdtree"`` median-splits to balance mesh count per tile.
    max_mesh_per_tile : int, optional
        A node becomes a leaf once it holds at most this many meshes
        (default ``1000``).
    max_size_m : float, optional
        A node becomes a leaf once the union of its meshes' footprint
        AABBs spans at most this many metres along its longer xy axis.
        ``None`` (default) disables the size check. When both
        ``max_mesh_per_tile`` and ``max_size_m`` are set, a node keeps
        subdividing until **both** budgets are satisfied — i.e. whichever
        constraint is more restrictive for a given region of data wins.
        Use this when mesh density is uneven (count alone can let a few
        widely-spaced meshes produce a very large tile).
    max_depth : int, optional
        Hard cap on tree depth.  ``None`` (default) subdivides until the budget
        is met.
    lod : bool, optional
        When ``False`` (default) internal nodes are pure grouping nodes and all
        geometry lives in the leaves.  When ``True`` each internal node also
        carries the ``lod_keep`` most prominent meshes (by footprint area) as
        a coarse ``REPLACE`` representation.
    lod_keep : int, optional
        Meshes kept at each internal node when ``lod=True``.  Defaults to
        ``max_mesh_per_tile``.
    error_factor : float, optional
        Geometric error of an internal node = ``node_xy_extent * error_factor``
        (default ``0.5``).  Leaves use ``0.0``.
    transform : numpy.ndarray, optional
        4×4 column-major placement matrix applied to the root (e.g. an ECEF
        matrix from :func:`~threedtiles_writer.ecef_transform`).
    name : str, optional
        Name assigned to the root node.

    Returns
    -------
    TileNode
        Root of the tree, with ``refine="REPLACE"`` throughout.

    Raises
    ------
    ValueError
        If ``strategy`` is not ``"quadtree"`` or ``"kdtree"``, or if ``meshes``
        resolves to zero meshes.

    Notes
    -----
    Both budgets are best-effort: a node that cannot be split further (e.g. a
    single mesh, or coincident centroids the split strategy can't
    separate) is still emitted as a leaf even if it exceeds
    ``max_mesh_per_tile`` and/or ``max_size_m`` — meshes are never clipped.

    Examples
    --------
    >>> from threedtiles_writer import build_mesh_tree, write_tileset_tree
    >>> root = build_mesh_tree(meshes, {"height": heights}, strategy="kdtree",
    ...                        max_mesh_per_tile=500)
    >>> ts = write_tileset_tree(root, "out/city", version="1.1")
    """
    if strategy not in _SPLITTERS:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected 'quadtree' or 'kdtree'."
        )
    split_fn = _SPLITTERS[strategy]
    root_bounds_fn = _bounding_quadrat if strategy == "quadtree" else _bounding_rectangle
    mesh_list = normalize_mesh_input(meshes)
    n = len(mesh_list)
    if n == 0:
        raise ValueError("build_mesh_tree requires at least one mesh.")
    keep_n = lod_keep if lod_keep is not None else max_mesh_per_tile

    # Per-mesh footprint AABB -> centroid (xy), footprint area (prominence),
    # and the AABB corners themselves (for the max_size_m leaf check).
    centroids = np.empty((n, 2), dtype=np.float64)
    areas = np.empty(n, dtype=np.float64)
    foot_min = np.empty((n, 2), dtype=np.float64)
    foot_max = np.empty((n, 2), dtype=np.float64)
    for i, mesh in enumerate(mesh_list):
        vmin = mesh.vertices.min(axis=0)
        vmax = mesh.vertices.max(axis=0)
        centroids[i] = ((vmin[:2] + vmax[:2]) / 2.0)
        areas[i] = float((vmax[0] - vmin[0]) * (vmax[1] - vmin[1]))
        foot_min[i] = vmin[:2]
        foot_max[i] = vmax[:2]

    def _footprint_extent(indices: npt.NDArray[np.int64]) -> float:
        """Return the longer xy side of the union of ``indices``' mesh AABBs."""
        span = foot_max[indices].max(axis=0) - foot_min[indices].min(axis=0)
        return float(span.max())

    def _leaf(indices: npt.NDArray[np.int64]) -> TileNode:
        """Build a leaf tile holding all meshes in ``indices``."""
        return TileNode.mesh(
            geometric_error=0.0,
            meshes=[mesh_list[i] for i in indices],
            attributes=_slice_attributes(attributes, indices),
            refine="REPLACE",
        )

    def _prominent(indices: npt.NDArray[np.int64], k: int) -> npt.NDArray[np.int64]:
        """Return the ``k`` largest-footprint meshes among ``indices``."""
        if len(indices) <= k:
            return indices
        order = indices[np.argsort(-areas[indices], kind="stable")]
        return order[:k]

    def _build(
        indices: npt.NDArray[np.int64],
        bmin: npt.NDArray[np.float64],
        bmax: npt.NDArray[np.float64],
        level: int,
    ) -> TileNode:
        """Recursively build the subtree for the meshes in ``indices``."""
        within_budget = len(indices) <= max_mesh_per_tile and (
            max_size_m is None or _footprint_extent(indices) <= max_size_m
        )
        if within_budget or (max_depth is not None and level >= max_depth):
            return _leaf(indices)

        groups = split_fn(indices, centroids, bmin, bmax)
        if len(groups) <= 1:  # split made no progress -> leaf (overflow bucket)
            return _leaf(indices)

        extent = float((bmax - bmin).max())
        ge = extent * error_factor

        if lod:
            keep = _prominent(indices, keep_n)
            node = TileNode.mesh(
                geometric_error=ge,
                meshes=[mesh_list[i] for i in keep],
                attributes=_slice_attributes(attributes, keep),
                refine="REPLACE",
            )
        else:
            node = TileNode(geometric_error=ge, refine="REPLACE")

        for j, (cidx, cbmin, cbmax) in enumerate(groups):
            node.children[f"c{j}"] = _build(cidx, cbmin, cbmax, level + 1)
        return node

    mn = centroids.min(axis=0)
    mx = centroids.max(axis=0)
    root_min, root_max = root_bounds_fn(mn, mx)

    root = _build(np.arange(n, dtype=np.int64), root_min, root_max, 0)
    if transform is not None:
        root.transform = transform
    if name is not None:
        root.name = name
    return root


def write_mesh_tiled(
    meshes: MeshLike | list[MeshLike],
    output_dir: Path | str,
    attributes: Mapping[str, Any] | None = None,
    *,
    strategy: Strategy = "quadtree",
    version: Literal["1.0", "1.1"] = "1.1",
    max_mesh_per_tile: int = 1000,
    max_size_m: float | None = None,
    max_depth: int | None = None,
    lod: bool = False,
    lod_keep: int | None = None,
    error_factor: float = 0.5,
    transform: np.ndarray | None = None,
    name: str | None = None,
    up_axis: Literal["z", "y"] = "z",
    binary: bool = True,
    overwrite: bool = False,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> TileSet:
    """Build a quadtree / k-d tree tileset from meshes in one call.

    Convenience wrapper around :func:`build_mesh_tree` +
    :func:`~threedtiles_writer.write_tileset_tree`.  Each tile is streamed to disk as
    the tree is traversed.

    Parameters
    ----------
    meshes : list of MeshData / trimesh / tuples
        The meshes to tile; each is one feature.
    output_dir : str or Path
        Directory to receive ``tileset.json`` and ``tiles/``; created if missing.
    attributes : dict, optional
        Per-mesh attribute columns (length ``len(meshes)``).
    strategy : {"quadtree", "kdtree"}, optional
        Partition strategy (see :func:`build_mesh_tree`).
    version : {"1.0", "1.1"}, optional
        ``"1.1"`` (default) writes GLB tiles; ``"1.0"`` writes B3DM tiles.
    max_mesh_per_tile, max_size_m, max_depth, lod, lod_keep, error_factor : optional
        Tiling controls; see :func:`build_mesh_tree`.
    transform : numpy.ndarray, optional
        4×4 placement matrix applied to the root tile.
    name : str, optional
        Name assigned to the root node; see :func:`build_mesh_tree`.
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input meshes.
    binary : bool, optional
        For ``version="1.1"`` only: ``True`` (default) writes ``.glb``.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` is replaced.
    precision_warning_threshold_m : float, optional
        Warn if quantizing a tile's vertices to the glTF/B3DM float32 storage
        format loses more than this many metres of precision (default 1 mm).
        Pass ``None`` to disable the check. See
        :func:`~threedtiles_writer.tiling.to_float32_checked`.
    bounding_volume_fn : callable, optional
        Strategy used to compute every tile's bounding volume from its z-up
        vertices. Defaults to
        :func:`~threedtiles_writer.tiling.compute_bounding_box` (AABB); pass
        :func:`~threedtiles_writer.tiling.compute_oriented_bounding_box` for a
        tighter, rotated box.

    Returns
    -------
    py3dtiles.tileset.TileSet
        The assembled tileset (already written to disk).  Exposes the root
        bounding volume and geometric error, useful for composing tilesets with
        :func:`~threedtiles_writer.write_external_index`.

    Examples
    --------
    >>> from threedtiles_writer import write_mesh_tiled, ecef_transform
    >>> write_mesh_tiled(meshes, "out/city", {"height": heights},
    ...                  strategy="kdtree", version="1.1",
    ...                  transform=ecef_transform(8.55, 47.37))
    """
    root = build_mesh_tree(
        meshes,
        attributes,
        strategy=strategy,
        max_mesh_per_tile=max_mesh_per_tile,
        max_size_m=max_size_m,
        max_depth=max_depth,
        lod=lod,
        lod_keep=lod_keep,
        error_factor=error_factor,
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
