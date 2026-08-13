"""3D Tiles 1.1 point-cloud writer: glTF ``POINTS`` primitive + structural metadata.

3D Tiles 1.1 replaces the legacy PNTS format with glTF tile content.  A point
cloud is written as a single ``mesh.primitive`` with ``mode = 0`` (POINTS), a
``POSITION`` accessor and an optional ``COLOR_0`` accessor, and **no index
buffer**.  Per-cloud attributes reuse the same ``EXT_mesh_features`` /
``EXT_structural_metadata`` injection as the mesh writer.

The glTF is hand-assembled (rather than via py3dtiles' mesh-oriented
``gltf_from_meshes``, which always emits triangles) using the buffer/accessor
helpers in :mod:`~threedtiles_writer.metadata_gltf`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pygltflib

from py3dtiles.tileset import TileSet
from py3dtiles.tileset.content.gltf import Gltf

from ..attributes import ColumnInfo, validate_and_classify
from ..pointcloud import PointCloudData, PointCloudLike, normalize_pointcloud_input
from ..tiling import (
    DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    BoundingVolumeFn,
    build_tileset,
    compute_bounding_box,
    concat_pointclouds,
    to_float32_checked,
)
from ..transforms import rotate_zup_to_yup
from .metadata_gltf import _append_accessor, _append_buffer_view, inject_metadata


def _base_gltf() -> pygltflib.GLTF2:
    """Create a minimal single-node, single-mesh glTF skeleton with an empty buffer."""
    gltf = pygltflib.GLTF2(
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0])],
        nodes=[pygltflib.Node(mesh=0)],
        meshes=[pygltflib.Mesh(primitives=[])],
        buffers=[pygltflib.Buffer(byteLength=0)],
    )
    gltf.set_binary_blob(b"")
    return gltf


def _build_points_gltf(
    clouds: list[PointCloudData],
    up_axis: Literal["z", "y"],
    out_path: Path,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
) -> tuple[pygltflib.GLTF2, np.ndarray, np.ndarray]:
    """Assemble a glTF ``POINTS`` primitive from a group of point clouds.

    Parameters
    ----------
    out_path : Path
        Destination file, used only to label a precision-loss warning.
    precision_warning_threshold_m : float, optional
        See :func:`~threedtiles_writer.tiling.to_float32_checked`.

    Returns
    -------
    gltf : pygltflib.GLTF2
        glTF object ready for metadata injection and GLB serialisation.
    positions_zup : numpy.ndarray
        Original z-up positions (for bounding-volume computation).
    feature_ids : numpy.ndarray
        Per-point feature index (which cloud each point belongs to).
    """
    positions_zup, colors, _normals, feature_ids = concat_pointclouds(clouds)

    positions: npt.NDArray[np.floating] = (
        rotate_zup_to_yup(positions_zup) if up_axis == "z" else positions_zup
    )
    positions = to_float32_checked(
        positions, str(out_path), precision_warning_threshold_m
    )

    gltf = _base_gltf()

    # POSITION accessor (requires min/max).
    pos_bv = _append_buffer_view(
        gltf, positions.tobytes(), target=pygltflib.ARRAY_BUFFER
    )
    pos_acc = _append_accessor(
        gltf, pos_bv, pygltflib.FLOAT, len(positions), "VEC3"
    )
    gltf.accessors[pos_acc].min = positions.min(axis=0).tolist()
    gltf.accessors[pos_acc].max = positions.max(axis=0).tolist()

    attributes = pygltflib.Attributes(POSITION=pos_acc)

    # COLOR_0 accessor: normalised UNSIGNED_BYTE VEC4 (4-byte aligned).  RGB is
    # promoted to RGBA so the per-element stride is a multiple of 4 as glTF
    # requires for vertex attributes.
    if colors is not None:
        if colors.shape[1] == 3:
            alpha = np.full((len(colors), 1), 255, dtype=np.uint8)
            colors = np.hstack([colors, alpha])
        col_bv = _append_buffer_view(
            gltf, colors.astype(np.uint8).tobytes(), target=pygltflib.ARRAY_BUFFER
        )
        col_acc = _append_accessor(
            gltf, col_bv, pygltflib.UNSIGNED_BYTE, len(colors), "VEC4", normalized=True
        )
        attributes.COLOR_0 = col_acc

    gltf.meshes[0].primitives.append(
        pygltflib.Primitive(attributes=attributes, mode=pygltflib.POINTS)
    )
    if clouds and len(clouds) == 1 and clouds[0].name:
        gltf.meshes[0].name = clouds[0].name

    return gltf, positions_zup, feature_ids


def write_points_glb_content(
    clouds: list[PointCloudData],
    columns: list[ColumnInfo],
    up_axis: Literal["z", "y"],
    out_path: Path,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> Any:
    """Build a glTF/GLB POINTS tile, write it to disk, and return its bounding volume.

    Reusable per-tile content writer shared by the flat 1.1 point-cloud writer
    (:func:`write_pointcloud_v1_1`) and the tree writer.

    Parameters
    ----------
    clouds : list of PointCloudData
        Point clouds for this tile; each becomes one feature.
    columns : list of ColumnInfo
        Attribute columns **already sliced to these clouds** (length of every
        column == ``len(clouds)``).  Pass an empty list for no metadata.
    up_axis : {"z", "y"}
        Input coordinate convention.  ``"z"`` triggers rotation to y-up.
    out_path : Path
        Full path of the file to write (``.glb`` → binary, else glTF + ``.bin``).
    precision_warning_threshold_m : float, optional
        Warn if quantizing this tile's positions to the glTF float32 storage
        format loses more than this many metres of precision. ``None``
        disables the check. See
        :func:`~threedtiles_writer.tiling.to_float32_checked`.
    bounding_volume_fn : callable, optional
        Strategy used to compute this tile's bounding volume from its z-up
        positions. Defaults to :func:`~threedtiles_writer.tiling.compute_bounding_box`
        (AABB); pass :func:`~threedtiles_writer.tiling.compute_oriented_bounding_box`
        for a tighter, rotated box.

    Returns
    -------
    BoundingVolumeBox
        Bounding volume in tileset CRS (z-up).
    """
    gltf, positions_zup, feature_ids = _build_points_gltf(
        clouds, up_axis, out_path, precision_warning_threshold_m
    )

    bv = (bounding_volume_fn or compute_bounding_box)(positions_zup)

    if columns:
        gltf = inject_metadata(gltf, feature_ids, columns, len(clouds))

    Gltf(gltf=gltf).save_as(out_path)
    return bv


def write_pointcloud_v1_1(
    clouds: PointCloudLike | Sequence[PointCloudLike],
    output_dir: Path | str,
    attributes: Mapping[str, Any] | None = None,
    *,
    transform: np.ndarray | None = None,
    up_axis: Literal["z", "y"] = "z",
    geometric_error: float = 100.0,
    refine: Literal["REPLACE", "ADD"] = "ADD",
    binary: bool = True,
    overwrite: bool = False,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> TileSet:
    """Write a **3D Tiles 1.1** point-cloud tileset (glTF ``POINTS`` + structural metadata).

    All input clouds are written into a single tile.  Each cloud becomes one
    *feature* (one ``_FEATURE_ID_0`` value, one row in the property table).  The
    output directory will contain:

    * ``tileset.json`` — the tileset descriptor with ``asset.version = "1.1"``
    * ``tiles/tile_0.glb`` — the GLB tile (or ``.gltf`` + ``.bin`` when
      ``binary=False``) with a ``POINTS`` primitive

    For level-of-detail spatial tiling of large clouds, use
    :func:`~threedtiles_writer.write_pointcloud_tiled`.

    Parameters
    ----------
    clouds : PointCloudData or list or trimesh.PointCloud or tuple
        A single cloud or list of clouds.  Each cloud becomes one feature.
    output_dir : str or Path
        Directory to receive ``tileset.json`` and ``tiles/``; created if missing.
    attributes : dict, optional
        Column-oriented attribute dictionary with one value per cloud/feature.
        Same rules and limitations as :func:`~threedtiles_writer.write_tileset_v1_1`
        (``"json"`` columns are not supported in structural metadata).
    transform : numpy.ndarray, optional
        4×4 column-major placement matrix.  Use
        :func:`~threedtiles_writer.ecef_transform` for a georeferenced matrix.
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input points.  ``"z"`` (default) is rotated
        to y-up for the glTF payload; ``"y"`` is written verbatim.
    geometric_error : float, optional
        Geometric error in metres for the root tile and the tileset.
    refine : {"REPLACE", "ADD"}, optional
        Tile refinement strategy.  ``"ADD"`` (the point-cloud convention) is the
        default.
    binary : bool, optional
        When ``True`` (default) write self-contained ``.glb``; when ``False``
        write ``.gltf`` + companion ``.bin``.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` is replaced; otherwise a
        pre-existing one raises :exc:`FileExistsError`.
    precision_warning_threshold_m : float, optional
        Warn if quantizing positions to the glTF float32 storage format loses
        more than this many metres of precision (default 1 mm). Pass ``None``
        to disable the check. See
        :func:`~threedtiles_writer.tiling.to_float32_checked`.
    bounding_volume_fn : callable, optional
        Strategy used to compute the root tile's bounding volume from its
        z-up positions. Defaults to
        :func:`~threedtiles_writer.tiling.compute_bounding_box` (AABB); pass
        :func:`~threedtiles_writer.tiling.compute_oriented_bounding_box` for a
        tighter, rotated box.

    Returns
    -------
    py3dtiles.tileset.TileSet
        The assembled tileset (already written to disk).

    Raises
    ------
    FileExistsError
        If ``tileset.json`` already exists and ``overwrite=False``.
    InvalidPointCloudError
        If any input cloud has invalid geometry.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import PointCloudData, write_pointcloud_v1_1
    >>> pts = np.random.rand(1000, 3).astype(np.float64)
    >>> write_pointcloud_v1_1(PointCloudData(pts), "out/pc11")

    See Also
    --------
    write_pointcloud_v1_0 : 3D Tiles 1.0 point-cloud writer (PNTS).
    write_pointcloud_tiled : Octree LOD tiling for large clouds.
    """
    output_dir = Path(output_dir)
    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    cloud_list = normalize_pointcloud_input(clouds)
    columns = validate_and_classify(attributes or {}, len(cloud_list))

    ts, root = build_tileset("1.1", geometric_error, refine, transform)

    fname = f"tile_0{'.glb' if binary else '.gltf'}"
    bv = write_points_glb_content(
        cloud_list,
        columns,
        up_axis,
        tile_dir / fname,
        precision_warning_threshold_m,
        bounding_volume_fn,
    )
    root.bounding_volume = bv
    root.content_uri = Path(f"tiles/{fname}")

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
