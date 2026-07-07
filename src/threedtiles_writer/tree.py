"""Hierarchical (tree) tileset writer.

While :func:`~threedtiles_writer.write_tileset_v1_0` and
:func:`~threedtiles_writer.write_tileset_v1_1` emit a single root tile with an
optional *flat* list of children, real 3D Tiles datasets are **trees**: nested
tiles whose per-level geometric error drives level-of-detail refinement.

:func:`write_tileset_tree` takes a dictionary-based tree of :class:`TileNode`
dataclasses, traverses it depth-first, and **writes each tile's content file to
disk as the node is visited** -- releasing that node's mesh data immediately
afterwards.  Only the lightweight ``Tile`` metadata (bounding box + content URI)
is retained until the final ``tileset.json`` is written, so peak memory stays
close to a single node's geometry rather than the whole dataset.

Coordinate / bounding-volume handling matches the flat writers: geometry is
rotated z-up -> y-up for the glTF payload (see
:mod:`~threedtiles_writer.transforms`), while bounding volumes stay in the z-up
tileset CRS.  Internal (grouping) nodes need no explicit bounding volume -- it is
computed from their children by py3dtiles' ``sync_bounding_volume_with_children``
when the tileset is serialised.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping

import numpy as np

from py3dtiles.tileset import Tile, TileSet

from .attributes import validate_and_classify
from .exceptions import Tiles3dWriterError, UnsupportedVersionError
from .mesh import MeshData, MeshLike, normalize_mesh_input
from .pointcloud import (
    PointCloudData,
    PointCloudLike,
    normalize_pointcloud_input,
)
from .tiling import SUPPORTED_VERSIONS, to_spec_version
from .writer_pnts import write_pnts_content
from .writer_points_glb import write_points_glb_content
from .writer_v10 import write_b3dm_content
from .writer_v11 import write_glb_content

Version = Literal["1.0", "1.1"]
Refine = Literal["REPLACE", "ADD"]
UpAxis = Literal["z", "y"]


@dataclass
class TileNode:
    """One node in an input tile tree.

    A node may carry geometry (becoming a content tile), act as a pure grouping
    node (no geometry, only children), or both.  Geometry is either **mesh**
    content (:attr:`meshes`, eager, or :attr:`load`, lazy) or **point-cloud**
    content (:attr:`pointclouds`); a single node carries one kind, not both.
    When :attr:`meshes` and :attr:`load` are both given, :attr:`load` wins and is
    the only one evaluated.

    Parameters
    ----------
    geometric_error : float
        Geometric error (in metres) written to this tile.  Supplied by the
        source data; it is the error incurred if this tile is rendered instead
        of refining to its children.  Leaf tiles typically use ``0.0``.
    meshes : MeshData or list of MeshData or tuple, optional
        Eager mesh geometry.  Each mesh becomes one feature (one ``_BATCHID`` /
        ``_FEATURE_ID_0``).  Accepts anything
        :func:`~threedtiles_writer.normalize_mesh_input` understands.
    pointclouds : PointCloudData or list or tuple, optional
        Point-cloud content for this tile.  Each cloud becomes one feature.
        Accepts anything :func:`~threedtiles_writer.normalize_pointcloud_input`
        understands.  Mutually exclusive with :attr:`meshes` / :attr:`load`;
        selects the PNTS (1.0) or glTF ``POINTS`` (1.1) content writer.
    load : callable, optional
        Lazy mesh geometry: a zero-argument callable returning the same kinds of
        value as :attr:`meshes`.  Invoked exactly once, when the node is
        visited; its result is written and then dropped.  Preferred over
        :attr:`meshes` when both are set.
    attributes : Mapping[str, array-like], optional
        Node-local attribute columns.  Each value must have exactly as many
        elements as the node has features (meshes or point clouds).  Same type
        rules as the flat writers.
    refine : {"REPLACE", "ADD"}, optional
        Refinement strategy for this tile.  ``None`` (default) is treated as
        ``"REPLACE"`` at write time.
    transform : numpy.ndarray, optional
        4x4 column-major placement matrix for this tile, in the parent's frame.
        Usually only set on the root (e.g. an ECEF matrix from
        :func:`~threedtiles_writer.ecef_transform`).
    name : str, optional
        Human-readable label for this node, used only in
        :exc:`~threedtiles_writer.Tiles3dWriterError` messages (e.g. when a
        node has neither geometry nor children).  It is not written to the
        tile content or ``tileset.json``.  To name the glTF mesh of a
        single-mesh tile, set :attr:`~threedtiles_writer.MeshData.name` on the
        mesh itself instead.
    children : dict of str to TileNode, optional
        Child nodes keyed by an arbitrary string id.  Insertion order is
        preserved in the output.

    Raises
    ------
    Tiles3dWriterError
        At write time, if a node has neither geometry nor children.
    """

    geometric_error: float
    meshes: MeshLike | list[MeshLike] | None = None
    pointclouds: PointCloudLike | list[PointCloudLike] | None = None
    load: Callable[[], MeshLike | list[MeshLike]] | None = None
    attributes: Mapping[str, Any] | None = None
    refine: Refine | None = None
    transform: np.ndarray | None = None
    name: str | None = None
    children: dict[str, "TileNode"] = field(default_factory=dict)

    def has_geometry(self) -> bool:
        """Return ``True`` if this node produces a content tile.

        Returns
        -------
        bool
            ``True`` when :attr:`meshes`, :attr:`pointclouds`, or :attr:`load`
            is set.
        """
        return (
            self.meshes is not None
            or self.pointclouds is not None
            or self.load is not None
        )

    def is_pointcloud(self) -> bool:
        """Return ``True`` if this node carries point-cloud (not mesh) content.

        Returns
        -------
        bool
            ``True`` when :attr:`pointclouds` is set.
        """
        return self.pointclouds is not None

    def resolve_meshes(self) -> list[MeshData]:
        """Resolve this node's geometry to a list of :class:`~threedtiles_writer.MeshData`.

        Evaluates :attr:`load` if present (preferred), otherwise normalises
        :attr:`meshes`.

        Returns
        -------
        list of MeshData
            One entry per feature; empty when the node has no mesh geometry.
        """
        if self.load is not None:
            return normalize_mesh_input(self.load())
        if self.meshes is not None:
            return normalize_mesh_input(self.meshes)
        return []

    def resolve_pointclouds(self) -> list[PointCloudData]:
        """Resolve this node's point-cloud content to a list of :class:`PointCloudData`.

        Returns
        -------
        list of PointCloudData
            One entry per feature; empty when the node has no point-cloud
            content.
        """
        if self.pointclouds is not None:
            return normalize_pointcloud_input(self.pointclouds)
        return []


@dataclass(frozen=True)
class _TreeContext:
    """Traversal-invariant settings shared across one ``write_tileset_tree`` run.

    Bundling these into a single object keeps the recursive :func:`_build_tile`
    signature down to the node itself.

    Parameters
    ----------
    tile_dir : Path
        Directory where tile content files are written.
    version : {"1.0", "1.1"}
        Output spec version; selects the content writer.
    up_axis : {"z", "y"}
        Input coordinate convention forwarded to the content writers.
    binary : bool
        For ``version="1.1"`` only: ``True`` writes ``.glb``, ``False`` writes
        ``.gltf``.  Ignored for ``version="1.0"``.
    counter : itertools.count
        Shared counter that assigns unique ``tile_N`` filenames in visit order.
    """

    tile_dir: Path
    version: Version
    up_axis: UpAxis
    binary: bool
    counter: "itertools.count[int]"


def _content_extension(version: Version, binary: bool, pointcloud: bool) -> str:
    """Return the tile-content file extension for a spec version and content kind.

    Parameters
    ----------
    version : {"1.0", "1.1"}
        Output spec version.
    binary : bool
        For ``version="1.1"`` only: ``True`` selects ``.glb``, ``False``
        selects ``.gltf``.  Ignored for ``version="1.0"``.
    pointcloud : bool
        ``True`` for point-cloud content (``.pnts`` in 1.0), ``False`` for mesh
        content (``.b3dm`` in 1.0).  Both kinds use glTF in 1.1.

    Returns
    -------
    str
        ``".glb"`` / ``".gltf"`` for 1.1; ``".pnts"`` (point cloud) or
        ``".b3dm"`` (mesh) for 1.0.

    Raises
    ------
    UnsupportedVersionError
        If ``version`` is not ``"1.0"`` or ``"1.1"``.
    """
    if version == "1.1":
        return ".glb" if binary else ".gltf"
    if version == "1.0":
        return ".pnts" if pointcloud else ".b3dm"
    raise UnsupportedVersionError(
        f"Unsupported 3D Tiles version {version!r}; expected one of {SUPPORTED_VERSIONS}."
    )


def _write_content(
    ctx: _TreeContext,
    node: TileNode,
    out_path: Path,
) -> tuple[Any, str]:
    """Resolve ``node``'s geometry, dispatch to the content writer, and return its result.

    Parameters
    ----------
    ctx : _TreeContext
        Traversal context; ``ctx.version`` selects the writer.
    node : TileNode
        The node whose geometry is written.
    out_path : Path
        Full path of the content file to write **without** the extension applied
        yet — the extension is chosen here from the content kind and appended.

    Returns
    -------
    bounding_volume : BoundingVolumeBox
        Bounding volume in tileset CRS (z-up).
    extension : str
        The content-file extension that was used.

    Raises
    ------
    UnsupportedVersionError
        If ``ctx.version`` is not ``"1.0"`` or ``"1.1"``.
    Tiles3dWriterError
        If the node's geometry resolves to zero features.
    """
    ext = _content_extension(ctx.version, ctx.binary, node.is_pointcloud())
    path = out_path.with_suffix(ext)

    if node.is_pointcloud():
        clouds = node.resolve_pointclouds()
        if not clouds:
            raise Tiles3dWriterError(
                f"Tile node {node.name or '<unnamed>'!r} resolved to zero point clouds."
            )
        columns = validate_and_classify(node.attributes or {}, len(clouds))
        if ctx.version == "1.1":
            bv = write_points_glb_content(clouds, columns, ctx.up_axis, path)
        elif ctx.version == "1.0":
            bv = write_pnts_content(clouds, columns, ctx.up_axis, path)
        else:
            raise UnsupportedVersionError(
                f"Unsupported 3D Tiles version {ctx.version!r}; expected one of {SUPPORTED_VERSIONS}."
            )
        return bv, ext

    meshes = node.resolve_meshes()
    if not meshes:
        raise Tiles3dWriterError(
            f"Tile node {node.name or '<unnamed>'!r} resolved to zero meshes."
        )
    columns = validate_and_classify(node.attributes or {}, len(meshes))
    if ctx.version == "1.1":
        bv = write_glb_content(meshes, columns, ctx.up_axis, path)
    elif ctx.version == "1.0":
        bv = write_b3dm_content(meshes, columns, ctx.up_axis, path)
    else:
        raise UnsupportedVersionError(
            f"Unsupported 3D Tiles version {ctx.version!r}; expected one of {SUPPORTED_VERSIONS}."
        )
    return bv, ext


def _build_tile(node: TileNode, ctx: _TreeContext) -> Tile:
    """Recursively build one :class:`~py3dtiles.tileset.Tile`, streaming content to disk.

    A node's geometry (if any) is written immediately and then released before
    recursing into children, keeping memory bounded to roughly one node's
    meshes at a time.

    Parameters
    ----------
    node : TileNode
        The input node to convert.
    ctx : _TreeContext
        Shared traversal context (output directory, version, filename counter).

    Returns
    -------
    py3dtiles.tileset.Tile
        The built tile, with its content file already written and its children
        attached.

    Raises
    ------
    Tiles3dWriterError
        If the node has geometry that resolves to zero meshes, or if it has
        neither geometry nor children.
    """
    tile = Tile(
        geometric_error=node.geometric_error,
        refine_mode=node.refine or "REPLACE",
    )
    # The transform must be set before children are attached so that
    # ``add_child`` maps child bounding volumes into this tile's frame.
    if node.transform is not None:
        tile.transform = node.transform

    if node.has_geometry():
        stem = ctx.tile_dir / f"tile_{next(ctx.counter)}"
        bv, ext = _write_content(ctx, node, stem)
        tile.bounding_volume = bv
        tile.content_uri = Path(f"tiles/{stem.with_suffix(ext).name}")

    for child in node.children.values():
        tile.add_child(_build_tile(child, ctx))

    if tile.bounding_volume is None and not node.children:
        raise Tiles3dWriterError(
            f"Tile node {node.name or '<unnamed>'!r} has neither geometry nor children."
        )
    return tile


def write_tileset_tree(
    root: TileNode,
    output_dir: Path | str,
    *,
    version: Version = "1.1",
    up_axis: UpAxis = "z",
    binary: bool = True,
    overwrite: bool = False,
) -> TileSet:
    """Write a hierarchical 3D Tiles tileset from a tree of :class:`TileNode`.

    The tree is traversed depth-first.  Each node that carries geometry is
    written to its own content file (``tiles/tile_N.glb`` / ``.gltf`` /
    ``.b3dm``) **at the moment it is visited**, and its meshes are released
    immediately, so the whole dataset never needs to be resident in memory at
    once.  After traversal, ``tileset.json`` is written; py3dtiles fills in the
    bounding volumes of grouping nodes from their children at that point.

    Parameters
    ----------
    root : TileNode
        Root of the input tree.  Its :attr:`~TileNode.geometric_error` is also
        used as the tileset-level geometric error.
    output_dir : str or Path
        Directory to receive ``tileset.json`` and the ``tiles/`` sub-directory;
        created if missing.
    version : {"1.0", "1.1"}, optional
        Output spec version.  ``"1.1"`` (default) writes GLB tiles with
        ``EXT_mesh_features`` / ``EXT_structural_metadata``; ``"1.0"`` writes
        B3DM tiles with a Batch Table.
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input meshes.  ``"z"`` (default) is rotated
        to y-up for the glTF payload.
    binary : bool, optional
        For ``version="1.1"`` only: ``True`` (default) writes ``.glb``; ``False``
        writes ``.gltf`` + companion ``.bin``.  Ignored for ``version="1.0"``.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` is replaced; otherwise a
        pre-existing one raises :exc:`FileExistsError`.

    Returns
    -------
    py3dtiles.tileset.TileSet
        The assembled tileset (already written to disk).

    Raises
    ------
    UnsupportedVersionError
        If ``version`` is not ``"1.0"`` or ``"1.1"``.
    FileExistsError
        If ``tileset.json`` exists and ``overwrite=False``.
    Tiles3dWriterError
        If any node has neither geometry nor children.
    InvalidMeshError, InvalidAttributesError
        Propagated from mesh / attribute validation.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import MeshData, TileNode, write_tileset_tree
    >>> leaf = TileNode(
    ...     geometric_error=0.0,
    ...     meshes=MeshData(
    ...         vertices=np.array([[0,0,0],[1,0,0],[0.5,1,0],[0.5,0.5,1]], np.float32),
    ...         faces=np.array([[0,1,2],[0,1,3],[1,2,3],[0,2,3]], np.uint32),
    ...     ),
    ... )
    >>> root = TileNode(geometric_error=50.0, children={"leaf": leaf})
    >>> ts = write_tileset_tree(root, "output/tree", version="1.1")

    See Also
    --------
    write_tileset_v1_0 : Flat 3D Tiles 1.0 writer.
    write_tileset_v1_1 : Flat 3D Tiles 1.1 writer.
    """
    # Validate the version up front so an unsupported value fails before any
    # directories or files are created.
    sv = to_spec_version(version)

    output_dir = Path(output_dir)
    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    ts = TileSet(geometric_error=root.geometric_error, spec_version=sv)

    ctx = _TreeContext(
        tile_dir=tile_dir,
        version=version,
        up_axis=up_axis,
        binary=binary,
        counter=itertools.count(),
    )
    ts.root_tile = _build_tile(root, ctx)

    tileset_json = output_dir / "tileset.json"
    if tileset_json.exists():
        if overwrite:
            tileset_json.unlink()
        else:
            raise FileExistsError(
                f"Tileset already exists at {tileset_json}. Pass overwrite=True to replace it."
            )
    ts.write_as_json(tileset_json)
    return ts


# ---------------------------------------------------------------------------
# Tree traversal / editing utilities
# ---------------------------------------------------------------------------


def iter_tile_nodes(root: TileNode) -> Iterator[TileNode]:
    """Iterate depth-first over every node in a :class:`TileNode` tree.

    Parameters
    ----------
    root : TileNode
        Root of the tree.

    Yields
    ------
    TileNode
        Each node, parents before children, in child insertion order.
    """
    yield root
    for child in root.children.values():
        yield from iter_tile_nodes(child)


def apply_to_tiles(
    root: TileNode,
    fn: Callable[[TileNode], Any],
    *,
    data_only: bool = True,
) -> TileNode:
    """Walk the tree and call ``fn`` on each node, for arbitrary in-place editing.

    ``fn`` receives the live :class:`TileNode` and may mutate it however it
    likes — geometry (:attr:`~TileNode.meshes` / :attr:`~TileNode.pointclouds`),
    :attr:`~TileNode.attributes`, and/or :attr:`~TileNode.transform`.  The return
    value is ignored.

    Bounding volumes are (re)computed from the node's geometry at write time, so
    geometry edits made here are reflected in the output automatically; you do
    not touch bounding volumes yourself.

    Parameters
    ----------
    root : TileNode
        Root of the tree (mutated in place).
    fn : callable
        ``fn(node) -> Any``.  Called once per visited node.
    data_only : bool, optional
        When ``True`` (default) only nodes that carry content
        (:meth:`TileNode.has_geometry`) are visited; grouping nodes are skipped.

    Returns
    -------
    TileNode
        The same ``root``.

    Notes
    -----
    Editing geometry arrays in place bypasses :class:`~threedtiles_writer.MeshData`
    validation.  Keep shapes/dtypes valid, or return fresh objects via
    :func:`dataclasses.replace` / :func:`bake_transform`.  If ``fn`` changes a
    node's feature count, update :attr:`~TileNode.attributes` to match or the
    write will raise.
    """
    for node in iter_tile_nodes(root):
        if data_only and not node.has_geometry():
            continue
        fn(node)
    return root


def apply_tile_transforms(
    root: TileNode,
    transform_fn: Callable[[TileNode], "np.ndarray | None"],
    *,
    data_only: bool = True,
) -> TileNode:
    """Set each node's :attr:`~TileNode.transform` from a user callable.

    Convenience wrapper over :func:`apply_to_tiles`: ``transform_fn(node)`` is
    called for each (content) node; a returned 4×4 matrix is assigned to
    ``node.transform``, and ``None`` leaves the node unchanged.

    Parameters
    ----------
    root : TileNode
        Root of the tree (mutated in place).
    transform_fn : callable
        ``transform_fn(node) -> numpy.ndarray | None``.  The matrix uses the same
        convention as the writers' ``transform`` argument and
        :func:`~threedtiles_writer.ecef_transform` (a 4×4 as consumed by py3dtiles).
    data_only : bool, optional
        When ``True`` (default) only content nodes are considered.

    Returns
    -------
    TileNode
        The same ``root``.

    Notes
    -----
    Tile transforms **compose down the tree**: a node's transform is relative to
    its parent's frame and stacks on any ancestor transform (e.g. a root ECEF
    matrix).  For independent absolute placement per tile, build the tree without
    a root transform, or return parent-relative matrices.
    """

    def _set(node: TileNode) -> None:
        """Assign ``transform_fn(node)`` to the node's transform, if not ``None``."""
        matrix = transform_fn(node)
        if matrix is not None:
            node.transform = np.asarray(matrix, dtype=np.float64)

    return apply_to_tiles(root, _set, data_only=data_only)


def bake_transform(
    obj: "MeshData | PointCloudData",
    matrix: np.ndarray,
) -> "MeshData | PointCloudData":
    """Return a copy of a mesh / point cloud with a 4×4 transform baked into its geometry.

    Positions are transformed by the affine ``matrix`` (``p' = M · [x, y, z, 1]``);
    normals, if present, are transformed by the inverse-transpose of the linear
    part so they stay correct under non-uniform scale, then re-normalised.  Colours
    and attributes are carried over unchanged.

    Use this when you want to move the geometry itself, rather than set a tile
    transform.  (Do not both bake a matrix here **and** set the same matrix as a
    tile transform — it would be applied twice.)
    However, if you want to reduce the coordinate values, bake the inverse of the
    transform that you set as tile transform.

    Parameters
    ----------
    obj : MeshData or PointCloudData
        The geometry to transform.
    matrix : numpy.ndarray
        A 4×4 affine matrix in the same convention as
        :func:`~threedtiles_writer.ecef_transform` (``p' = M · p``).

    Returns
    -------
    MeshData or PointCloudData
        A new instance of the same type with transformed geometry.

    Raises
    ------
    TypeError
        If ``obj`` is neither a ``MeshData`` nor a ``PointCloudData``.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4):
        raise ValueError(f"matrix must be 4x4; got shape {m.shape}")
    linear = m[:3, :3]
    translation = m[:3, 3]

    def _positions(p: np.ndarray) -> np.ndarray:
        """Apply the affine to an (n, 3) position array."""
        return ((linear @ p.T).T + translation).astype(np.float32)

    def _normals(n: np.ndarray) -> np.ndarray:
        """Transform an (n, 3) normal array by the inverse-transpose, re-normalised."""
        nrm = (np.linalg.inv(linear).T @ n.T).T
        lengths = np.linalg.norm(nrm, axis=1, keepdims=True)
        lengths = np.where(lengths == 0, 1.0, lengths)
        return (nrm / lengths).astype(np.float32)

    if isinstance(obj, MeshData):
        return replace(
            obj,
            vertices=_positions(obj.vertices),
            normals=_normals(obj.normals) if obj.normals is not None else None,
        )
    if isinstance(obj, PointCloudData):
        return replace(
            obj,
            positions=_positions(obj.positions),
            normals=_normals(obj.normals) if obj.normals is not None else None,
        )
    raise TypeError(
        f"bake_transform expects MeshData or PointCloudData; got {type(obj).__name__}"
    )
