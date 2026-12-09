"""Tile grouping, bounding volume computation, and tileset assembly helpers."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Sequence

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .pointcloud import PointCloudData

from py3dtiles.tileset import Tile, TileSet
from py3dtiles.tileset.bounding_volume import BoundingVolume
from py3dtiles.tileset.bounding_volume_box import BoundingVolumeBox
from py3dtiles.tileset.tileset import SpecVersion

from .exceptions import UnsupportedVersionError
from .mesh import MeshData
from .transforms import identity_transform

#: 3D Tiles spec versions this package can write.
SUPPORTED_VERSIONS: tuple[str, ...] = ("1.0", "1.1")

#: Default maximum tolerated float32-round-trip error (metres) for
#: :func:`to_float32_checked`, applied by every content writer's
#: ``precision_warning_threshold_m`` parameter.
DEFAULT_PRECISION_WARNING_THRESHOLD_M: float = 1e-3


def index_dtype(vertex_count: int) -> type[np.unsignedinteger]:
    """Return the smallest glTF-safe index dtype for a tile of ``vertex_count`` vertices.

    ``uint16`` is used when every index fits below the primitive-restart value
    ``0xFFFF``; otherwise ``uint32``.  Writing 16-bit indices works around
    CesiumJS ``debugWireframe`` corrupting ``UNSIGNED_INT`` primitives with
    fewer than 65,536 vertices (CesiumGS/cesium#13815) and shrinks the tile.
    """
    return np.uint16 if vertex_count < 65_535 else np.uint32


def to_float32_checked(
    coords: npt.NDArray[np.floating],
    label: str,
    threshold: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
) -> npt.NDArray[np.float32]:
    """Cast ``coords`` to float32, warning if the cast measurably loses precision.

    This is the one place tile-local vertex/point coordinates are quantized to
    the glTF/PNTS-mandated float32 storage format -- everywhere upstream
    (``MeshData``, ``PointCloudData``, ``bake_transform``,
    ``apply_tile_transforms``) keeps them in float64. Coordinates that are
    still large in magnitude at this point (e.g. because a caller skipped
    recentering the tile onto a local origin) lose absolute precision when
    quantized; this warns instead of silently degrading the output.

    Parameters
    ----------
    coords : numpy.ndarray
        Coordinates about to be written into a float32 buffer.
    label : str
        Identifies the affected tile/content in the warning message (e.g. the
        output file path).
    threshold : float, optional
        Maximum tolerated per-component round-trip error, in the same units as
        ``coords`` (metres for tileset coordinates). ``None`` disables the
        check. Defaults to :data:`DEFAULT_PRECISION_WARNING_THRESHOLD_M`
        (1 mm).

    Returns
    -------
    numpy.ndarray
        ``coords`` cast to float32.
    """
    quantized = coords.astype(np.float32)
    if threshold is not None and coords.size:
        error = np.abs(coords.astype(np.float64) - quantized.astype(np.float64))
        max_error = float(error.max())
        if max_error > threshold:
            warnings.warn(
                f"{label}: casting coordinates to float32 loses up to "
                f"{max_error:.6g} m of precision (threshold {threshold:.6g} m). "
                "Coordinates this far from the origin likely need an "
                "additional recentering step (see apply_tile_transforms / "
                "reduce_tile_coordinates) before writing.",
                stacklevel=2,
            )
    return quantized


def to_spec_version(version: str) -> SpecVersion:
    """Map a 3D Tiles version string to a py3dtiles :class:`SpecVersion`.

    The mapping is explicit: an unrecognised version raises rather than
    silently defaulting to one of the supported versions.

    Parameters
    ----------
    version : {"1.0", "1.1"}
        Target 3D Tiles specification version.

    Returns
    -------
    py3dtiles.tileset.tileset.SpecVersion
        ``SpecVersion.V1_1`` for ``"1.1"``; ``SpecVersion.V1_0`` for ``"1.0"``.

    Raises
    ------
    UnsupportedVersionError
        If ``version`` is not one of :data:`SUPPORTED_VERSIONS`.
    """
    if version == "1.1":
        return SpecVersion.V1_1
    if version == "1.0":
        return SpecVersion.V1_0
    raise UnsupportedVersionError(
        f"Unsupported 3D Tiles version {version!r}; expected one of {SUPPORTED_VERSIONS}."
    )


#: Pluggable bounding-volume computation strategy: takes an ``(n, 3)``
#: vertex/point array in tileset CRS (z-up) and returns a bounding volume for
#: it.  Passed as ``bounding_volume_fn`` to the writers; when ``None`` they
#: default to :func:`compute_bounding_box` (AABB).  Any callable matching this
#: signature works, e.g. :func:`compute_oriented_bounding_box`.
BoundingVolumeFn = Callable[[npt.NDArray[np.floating]], BoundingVolume]


def compute_bounding_box(
    vertices: npt.NDArray[np.floating],
) -> BoundingVolumeBox:
    """Build an axis-aligned ``BoundingVolumeBox`` from a vertex array.

    The box is computed as the axis-aligned bounding box (AABB) of all
    vertices.  Vertices must be expressed in tileset CRS (z-up) because
    bounding volumes are always in the tileset coordinate system, not in the
    y-up glTF coordinate system.

    Parameters
    ----------
    vertices : numpy.ndarray
        Shape ``(n, 3)``, typically float64, in z-up tileset CRS.

    Returns
    -------
    py3dtiles.tileset.bounding_volume_box.BoundingVolumeBox
        A fully initialised bounding volume box (centre + three half-axes).
    """
    mn = vertices.min(axis=0).astype(np.float64)
    mx = vertices.max(axis=0).astype(np.float64)
    center = (mn + mx) / 2.0
    half = (mx - mn) / 2.0

    return BoundingVolumeBox.from_list(
        [
            center[0],
            center[1],
            center[2],
            half[0],
            0.0,
            0.0,
            0.0,
            half[1],
            0.0,
            0.0,
            0.0,
            half[2],
        ]
    )


def compute_oriented_bounding_box(
    vertices: npt.NDArray[np.floating],
) -> BoundingVolumeBox:
    """Build an oriented ``BoundingVolumeBox`` (OBB) from a vertex array via PCA.

    The box's three half-axes are aligned with the principal axes of the
    vertex distribution (eigenvectors of the covariance matrix) instead of
    the tileset's X/Y/Z axes, giving a tighter fit for geometry that is
    rotated relative to those axes.  This is a PCA-based approximation, not
    the true minimum-volume OBB.

    Vertices must be expressed in tileset CRS (z-up); see
    :func:`compute_bounding_box`.

    Parameters
    ----------
    vertices : numpy.ndarray
        Shape ``(n, 3)``, typically float64, in z-up tileset CRS.

    Returns
    -------
    py3dtiles.tileset.bounding_volume_box.BoundingVolumeBox
        A fully initialised bounding volume box (centre + three, generally
        non-axis-aligned, half-axes).
    """
    pts = vertices.astype(np.float64)
    mean = pts.mean(axis=0)
    centered = pts - mean

    _eigvals, eigvecs = np.linalg.eigh(np.cov(centered, rowvar=False))

    local = centered @ eigvecs
    mn = local.min(axis=0)
    mx = local.max(axis=0)
    half = (mx - mn) / 2.0
    center = mean + eigvecs @ ((mn + mx) / 2.0)

    axes = eigvecs * half
    return BoundingVolumeBox.from_list(
        [
            center[0],
            center[1],
            center[2],
            axes[0, 0],
            axes[1, 0],
            axes[2, 0],
            axes[0, 1],
            axes[1, 1],
            axes[2, 1],
            axes[0, 2],
            axes[1, 2],
            axes[2, 2],
        ]
    )


def concat_meshes(
    meshes: list[MeshData],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint32],
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.uint32],
]:
    """Concatenate a group of meshes into single flat arrays for one tile.

    Face indices are rebased so that each mesh's triangles reference into the
    global vertex array.  Per-vertex feature IDs are assigned so that every
    vertex from mesh *i* receives feature ID *i*.

    Normals and UVs are included only when **all** meshes in the group provide
    them; otherwise those outputs are ``None``.

    Parameters
    ----------
    meshes : list of MeshData
        The meshes to concatenate; all must have compatible geometry.

    Returns
    -------
    vertices : numpy.ndarray
        Shape ``(total_verts, 3)``, dtype ``float64`` (not yet quantized to
        the glTF float32 storage format -- see
        :func:`~threedtiles_writer.tiling.to_float32_checked`).
    faces : numpy.ndarray
        Shape ``(total_faces, 3)``, dtype ``uint32``, rebased indices.
    normals : numpy.ndarray or None
        Shape ``(total_verts, 3)``, dtype ``float32``, or ``None``.
    uvs : numpy.ndarray or None
        Shape ``(total_verts, 2)``, dtype ``float32``, or ``None``.
    feature_ids : numpy.ndarray
        Shape ``(total_verts,)``, dtype ``uint32``.  Entry *j* is the
        index of the mesh that vertex *j* belongs to.
    """
    all_v, all_f, all_fids = [], [], []
    # Kept only if *every* mesh provides them (length check below).
    all_n = [m.normals for m in meshes if m.normals is not None]
    all_u = [m.uvs for m in meshes if m.uvs is not None]

    offset = 0
    for fid, mesh in enumerate(meshes):
        n = len(mesh.vertices)
        all_v.append(mesh.vertices)
        all_f.append(mesh.faces + offset)
        all_fids.append(np.full(n, fid, dtype=np.uint32))
        offset += n

    vertices = np.vstack(all_v).astype(np.float64)
    faces = np.vstack(all_f).astype(np.uint32)
    normals = (
        np.vstack(all_n).astype(np.float32) if len(all_n) == len(meshes) else None
    )
    uvs = np.vstack(all_u).astype(np.float32) if len(all_u) == len(meshes) else None
    feature_ids = np.concatenate(all_fids).astype(np.uint32)
    return vertices, faces, normals, uvs, feature_ids


def concat_pointclouds(
    clouds: list["PointCloudData"],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.uint8] | None,
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.uint32],
]:
    """Concatenate a group of point clouds into single flat arrays for one tile.

    Per-point feature IDs are assigned so that every point from cloud *i*
    receives feature ID *i* (used for per-cloud structural metadata in 1.1).

    Colours and normals are included only when **all** clouds in the group
    provide them; otherwise those outputs are ``None``.  When colours are
    present but mix RGB and RGBA widths, all are promoted to RGBA.

    Parameters
    ----------
    clouds : list of PointCloudData
        The clouds to concatenate.

    Returns
    -------
    positions : numpy.ndarray
        Shape ``(total_points, 3)``, dtype ``float64`` (not yet quantized to
        the glTF/PNTS float32 storage format -- see
        :func:`~threedtiles_writer.tiling.to_float32_checked`).
    colors : numpy.ndarray or None
        Shape ``(total_points, 3 or 4)``, dtype ``uint8``, or ``None``.
    normals : numpy.ndarray or None
        Shape ``(total_points, 3)``, dtype ``float32``, or ``None``.
    feature_ids : numpy.ndarray
        Shape ``(total_points,)``, dtype ``uint32``.  Entry *j* is the index of
        the cloud that point *j* belongs to.
    """
    all_c = [c.colors for c in clouds if c.colors is not None]
    all_n = [c.normals for c in clouds if c.normals is not None]

    positions = np.vstack([c.positions for c in clouds]).astype(np.float64)
    colors = stack_colors(all_c) if len(all_c) == len(clouds) else None
    normals = (
        np.vstack(all_n).astype(np.float32) if len(all_n) == len(clouds) else None
    )
    feature_ids = np.concatenate(
        [np.full(len(c.positions), fid, dtype=np.uint32) for fid, c in enumerate(clouds)]
    )
    return positions, colors, normals, feature_ids


def stack_colors(colors: list[npt.NDArray[np.uint8]]) -> npt.NDArray[np.uint8]:
    """Stack per-cloud colour arrays, padding RGB to RGBA if any cloud has alpha.

    Parameters
    ----------
    colors : list of numpy.ndarray
        Colour arrays of shape ``(n_i, 3)`` or ``(n_i, 4)``, dtype ``uint8``.

    Returns
    -------
    numpy.ndarray
        Shape ``(sum n_i, 3 or 4)``, dtype ``uint8``. RGB inputs are padded
        with an opaque alpha of 255 when any input is RGBA.
    """
    if any(col.shape[1] == 4 for col in colors):
        colors = [
            np.hstack([col, np.full((len(col), 1), 255, dtype=np.uint8)])
            if col.shape[1] == 3
            else col
            for col in colors
        ]
    return np.vstack(colors).astype(np.uint8)


def build_tileset(
    spec_version: str,
    geometric_error: float,
    refine: Literal["REPLACE", "ADD"],
    transform: npt.NDArray | None,
) -> tuple[TileSet, Tile]:
    """Create a :class:`~py3dtiles.tileset.TileSet` with a configured root tile.

    Parameters
    ----------
    spec_version : {"1.0", "1.1"}
        3D Tiles specification version.  Controls the ``asset.version`` field
        in ``tileset.json``.
    geometric_error : float
        Geometric error (in metres) for both the tileset and the root tile.
    refine : {"REPLACE", "ADD"}
        Refinement strategy written to the root tile.
    transform : numpy.ndarray or None
        4×4 column-major placement matrix.  If ``None``, the root tile has no
        explicit transform (equivalent to the identity).

    Returns
    -------
    tileset : py3dtiles.tileset.TileSet
    root_tile : py3dtiles.tileset.Tile
        The root tile of ``tileset``; ready for ``bounding_volume`` and
        ``content_uri`` to be set.

    Raises
    ------
    UnsupportedVersionError
        If ``spec_version`` is not ``"1.0"`` or ``"1.1"``.
    """
    sv = to_spec_version(spec_version)
    ts = TileSet(geometric_error=geometric_error, spec_version=sv)

    root = ts.root_tile
    root.geometric_error = geometric_error
    root.set_refine_mode(refine)

    if transform is not None:
        root.transform = transform

    return ts, root
