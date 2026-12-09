"""3D Tiles 1.0 point-cloud writer: PNTS tile content + Batch Table metadata.

PNTS is the legacy point-cloud tile format.  Unlike B3DM/GLB content, PNTS
positions live directly in the tileset coordinate system (z-up) and are **not**
subject to the runtime y-up correction, so y-up input is rotated to z-up at
write time (the mirror of what the mesh writers do for glTF payloads).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from py3dtiles.tileset import TileSet
from py3dtiles.tileset.content.pnts import Pnts
from py3dtiles.tileset.content.pnts_feature_table import (
    PntsFeatureTableHeader,
    SemanticPoint,
)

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
from ..transforms import rotate_yup_to_zup
from .batch_table_utils import build_batch_table


def write_pnts_content(
    clouds: list[PointCloudData],
    columns: list[ColumnInfo],
    up_axis: Literal["z", "y"],
    out_path: Path,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> Any:
    """Build a PNTS tile from point clouds, write it to disk, and return its bounding volume.

    This is the reusable per-tile content writer shared by the flat 1.0
    point-cloud writer (:func:`write_pointcloud_v1_0`) and the tree writer.

    Parameters
    ----------
    clouds : list of PointCloudData
        Point clouds for this tile; each becomes one feature (one ``BATCH_ID``
        row in the Batch Table).
    columns : list of ColumnInfo
        Attribute columns **already sliced to these clouds** (length of every
        column == ``len(clouds)``).  Pass an empty list for no Batch Table.
    up_axis : {"z", "y"}
        Input coordinate convention.  ``"y"`` triggers rotation to z-up.
    out_path : Path
        Full path of the ``.pnts`` file to write.
    precision_warning_threshold_m : float, optional
        Warn if quantizing this tile's positions to the PNTS float32 storage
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
    positions, colors, normals, _feature_ids = concat_pointclouds(clouds)

    if up_axis == "y":
        positions = rotate_yup_to_zup(positions)
        if normals is not None:
            normals = rotate_yup_to_zup(normals)

    bv = (bounding_volume_fn or compute_bounding_box)(positions)

    n_points = len(positions)
    color_semantic: Literal[SemanticPoint.RGB, SemanticPoint.RGBA] | None = None
    if colors is not None:
        color_semantic = SemanticPoint.RGBA if colors.shape[1] == 4 else SemanticPoint.RGB
    normal_semantic: Literal[SemanticPoint.NORMAL] | None = (
        SemanticPoint.NORMAL if normals is not None else None
    )

    header = PntsFeatureTableHeader.from_semantic(
        SemanticPoint.POSITION,
        color_semantic,
        normal_semantic,
        n_points,
    )

    pnts = Pnts.from_features(
        header,
        to_float32_checked(
            positions, str(out_path), precision_warning_threshold_m
        ).ravel(),
        colors.astype(np.uint8).ravel() if colors is not None else None,
        normals.astype(np.float32).ravel() if normals is not None else None,
    )

    bt = build_batch_table(columns)
    if bt is not None:
        pnts.body.batch_table = bt
        pnts.sync()

    pnts.save_as(out_path)
    return bv


def write_pointcloud_v1_0(
    clouds: PointCloudLike | Sequence[PointCloudLike],
    output_dir: Path | str,
    attributes: Mapping[str, Any] | None = None,
    *,
    transform: np.ndarray | None = None,
    up_axis: Literal["z", "y"] = "z",
    geometric_error: float = 100.0,
    refine: Literal["REPLACE", "ADD"] = "ADD",
    overwrite: bool = False,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> TileSet:
    """Write a **3D Tiles 1.0** point-cloud tileset (PNTS + Batch Table).

    All input clouds are written into a single tile.  Each cloud becomes one
    *feature* (one Batch Table row).  The output directory will contain:

    * ``tileset.json`` — the tileset descriptor with ``asset.version = "1.0"``
    * ``tiles/tile_0.pnts`` — the PNTS tile

    For level-of-detail spatial tiling of large clouds, use
    :func:`~threedtiles_writer.write_pointcloud_tiled`.

    Parameters
    ----------
    clouds : PointCloudData or list or trimesh.PointCloud or tuple
        A single cloud or a list of clouds.  Each cloud becomes one feature.
        Accepted types: :class:`~threedtiles_writer.PointCloudData`,
        ``trimesh.PointCloud`` (requires the ``trimesh`` extra), or a
        ``(positions[, colors[, normals]])`` tuple of numpy arrays.
    output_dir : str or Path
        Directory where ``tileset.json`` and the ``tiles/`` sub-directory are
        written.  Created if it does not exist.
    attributes : dict, optional
        Column-oriented attribute dictionary with one value per cloud/feature.
        Same rules as the mesh writers.
    transform : numpy.ndarray, optional
        4×4 column-major placement matrix.  Use
        :func:`~threedtiles_writer.ecef_transform` for a georeferenced matrix.
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input points.  ``"z"`` (default) is the
        tileset CRS and is written verbatim; ``"y"`` is rotated to z-up.
    geometric_error : float, optional
        Geometric error in metres for the root tile and the tileset.
    refine : {"REPLACE", "ADD"}, optional
        Tile refinement strategy.  ``"ADD"`` (the point-cloud convention) is the
        default.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` is replaced; otherwise a
        pre-existing one raises :exc:`FileExistsError`.
    precision_warning_threshold_m : float, optional
        Warn if quantizing positions to the PNTS float32 storage format loses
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
    >>> from threedtiles_writer import PointCloudData, write_pointcloud_v1_0
    >>> pts = np.random.rand(1000, 3).astype(np.float64)
    >>> rgb = (np.random.rand(1000, 3) * 255).astype(np.uint8)
    >>> write_pointcloud_v1_0(PointCloudData(pts, colors=rgb), "out/pc10")

    See Also
    --------
    write_pointcloud_v1_1 : 3D Tiles 1.1 point-cloud writer (glTF POINTS).
    write_pointcloud_tiled : Octree LOD tiling for large clouds.
    """
    output_dir = Path(output_dir)
    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    cloud_list = normalize_pointcloud_input(clouds)
    columns = validate_and_classify(attributes or {}, len(cloud_list))

    ts, root = build_tileset("1.0", geometric_error, refine, transform)

    bv = write_pnts_content(
        cloud_list,
        columns,
        up_axis,
        tile_dir / "tile_0.pnts",
        precision_warning_threshold_m,
        bounding_volume_fn,
    )
    root.bounding_volume = bv
    root.content_uri = Path("tiles/tile_0.pnts")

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
