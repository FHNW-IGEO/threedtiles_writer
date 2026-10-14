"""3D Tiles 1.0 writer: B3DM tile content + Batch Table metadata."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from py3dtiles.tileset import TileSet
from py3dtiles.tileset.content.b3dm import B3dm
from py3dtiles.tileset.content.gltf_utils import GltfMesh, GltfPrimitive

from ..attributes import ColumnInfo, validate_and_classify
from ..mesh import MeshData, MeshLike, normalize_mesh_input
from ..tiling import (
    DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    BoundingVolumeFn,
    build_tileset,
    compute_bounding_box,
    concat_meshes,
    index_dtype,
    to_float32_checked,
)
from ..transforms import rotate_zup_to_yup
from .batch_table_utils import build_batch_table


def write_b3dm_content(
    meshes: list[MeshData],
    columns: list[ColumnInfo],
    up_axis: Literal["z", "y"],
    out_path: Path,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> Any:
    """Build a B3DM tile from meshes, write it to disk, and return its bounding volume.

    This is the reusable per-tile content writer shared by both the flat 1.0
    writer (:func:`write_tileset_v1_0`) and the hierarchical tree writer
    (:func:`~threedtiles_writer.write_tileset_tree`).

    Parameters
    ----------
    meshes : list of MeshData
        Meshes for this tile; each becomes one feature (one ``_BATCHID``).
    columns : list of ColumnInfo
        Attribute columns **already sliced to these meshes** (length of every
        column == ``len(meshes)``).  Pass an empty list for no Batch Table.
    up_axis : {"z", "y"}
        Input coordinate convention.  ``"z"`` triggers rotation to y-up.
    out_path : Path
        Full path of the ``.b3dm`` file to write.
    precision_warning_threshold_m : float, optional
        Warn if quantizing this tile's vertices to the glTF float32 storage
        format loses more than this many metres of precision. ``None``
        disables the check. See
        :func:`~threedtiles_writer.tiling.to_float32_checked`.
    bounding_volume_fn : callable, optional
        Strategy used to compute this tile's bounding volume from its z-up
        vertices. Defaults to :func:`~threedtiles_writer.tiling.compute_bounding_box`
        (AABB); pass :func:`~threedtiles_writer.tiling.compute_oriented_bounding_box`
        for a tighter, rotated box.

    Returns
    -------
    BoundingVolumeBox
        Bounding volume in tileset CRS (z-up).
    """
    vertices_zup, faces, normals_zup, uvs, feature_ids = concat_meshes(meshes)

    bv = (bounding_volume_fn or compute_bounding_box)(vertices_zup)

    vertices: npt.NDArray[np.floating]
    if up_axis == "z":
        vertices = rotate_zup_to_yup(vertices_zup)
        normals = rotate_zup_to_yup(normals_zup) if normals_zup is not None else None
    else:
        vertices = vertices_zup
        normals = normals_zup

    vertices = to_float32_checked(
        vertices, str(out_path), precision_warning_threshold_m
    )

    bt = build_batch_table(columns)

    idx_dtype = index_dtype(len(vertices))
    primitives = []
    face_offset = 0
    for mesh in meshes:
        n_faces = len(mesh.faces)
        primitives.append(GltfPrimitive(
            triangles=faces[face_offset:face_offset + n_faces].astype(idx_dtype),
            material=mesh.material,
            texture_uri=mesh.texture_uri,
        ))
        face_offset += n_faces

    gltf_mesh = GltfMesh(
        points=vertices,
        normals=normals,
        uvs=uvs,
        primitives=primitives,
        batchids=feature_ids.astype(np.uint32),
    )
    b3dm = B3dm.from_meshes([gltf_mesh], bt)
    b3dm.save_as(out_path)
    return bv


def write_tileset_v1_0(
    meshes: MeshLike | Sequence[MeshLike],
    output_dir: Path | str,
    attributes: Mapping[str, Any] | None = None,
    *,
    transform: np.ndarray | None = None,
    up_axis: Literal["z", "y"] = "z",
    geometric_error: float = 100.0,
    refine: Literal["REPLACE", "ADD"] = "REPLACE",
    overwrite: bool = False,
    no_data: Mapping[str, int | float] | None = None,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> TileSet:
    """Write a **3D Tiles 1.0** tileset (B3DM + Batch Table).

    All input meshes are written into a single tile.  Each mesh becomes one
    *feature* (one ``_BATCHID`` in the glTF, one row in the Batch Table).  The
    output directory will contain:

    * ``tileset.json`` — the tileset descriptor with ``asset.version = "1.0"``
    * ``tiles/tile_0.b3dm`` — the B3DM tile

    For nested level-of-detail hierarchies, use
    :func:`~threedtiles_writer.write_tileset_tree`.

    Parameters
    ----------
    meshes : MeshData or list of MeshData or trimesh.Trimesh or tuple
        A single mesh or a list of meshes.  Each mesh becomes one feature.
        Accepted types: :class:`~threedtiles_writer.MeshData`, ``trimesh.Trimesh``
        (requires the ``trimesh`` extra), or a ``(vertices, faces)`` /
        ``(vertices, faces, normals)`` tuple of numpy arrays.
    output_dir : str or Path
        Directory where ``tileset.json`` and the ``tiles/`` sub-directory are
        written.  The directory is created if it does not exist.
    attributes : dict, optional
        Column-oriented attribute dictionary.  Keys are property names; values
        are sequences of exactly ``len(meshes)`` elements — one per
        feature/mesh.  Supported column types:

        * ``numpy.ndarray`` (1-D or 2-D) — stored as binary in the Batch Table
        * ``list[str]`` — stored as JSON strings
        * ``list[bool]`` — stored as JSON booleans
        * Mixed Python objects — stored verbatim as JSON

    transform : numpy.ndarray, optional
        4×4 column-major placement matrix (``float64``).  Use
        :func:`~threedtiles_writer.ecef_transform` to generate a georeferenced
        matrix.  When ``None`` the tile has no explicit transform (identity).
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input meshes.  ``"z"`` (default) means
        z-up; the writer rotates geometry to y-up before writing the glTF
        payload inside B3DM.  Pass ``"y"`` if your meshes are already y-up.
    geometric_error : float, optional
        Geometric error in metres for the root tile and the tileset.
        Defaults to ``100.0``.
    refine : {"REPLACE", "ADD"}, optional
        Tile refinement strategy.  ``"REPLACE"`` (default) replaces the parent
        with its children; ``"ADD"`` adds children on top of the parent.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` in ``output_dir`` is
        deleted before writing.  Raises :exc:`FileExistsError` when ``False``
        and the file already exists.
    no_data : Mapping[str, int | float], optional
        Accepted for API symmetry with :func:`write_tileset_v1_1`, but has no
        effect here: 3D Tiles 1.0 Batch Tables have no ``noData`` schema
        slot. Pass a numeric column with the no_data_value already baked in
        if you want it to round-trip as ordinary data.
    precision_warning_threshold_m : float, optional
        Warn if quantizing vertices to the glTF float32 storage format loses
        more than this many metres of precision (default 1 mm). Pass ``None``
        to disable the check. See
        :func:`~threedtiles_writer.tiling.to_float32_checked`.
    bounding_volume_fn : callable, optional
        Strategy used to compute the root tile's bounding volume from its
        z-up vertices. Defaults to
        :func:`~threedtiles_writer.tiling.compute_bounding_box` (AABB); pass
        :func:`~threedtiles_writer.tiling.compute_oriented_bounding_box` for a
        tighter, rotated box.

    Returns
    -------
    py3dtiles.tileset.TileSet
        The assembled tileset object (already written to disk).

    Raises
    ------
    FileExistsError
        If ``tileset.json`` already exists and ``overwrite=False``.
    InvalidMeshError
        If any input mesh has an invalid geometry.
    InvalidAttributesError
        If any attribute column has the wrong number of values.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import MeshData, write_tileset_v1_0, ecef_transform
    >>>
    >>> vertices = np.array([[0,0,0],[1,0,0],[0.5,1,0],[0.5,0.5,1]], dtype=np.float64)
    >>> faces    = np.array([[0,1,2],[0,1,3],[1,2,3],[0,2,3]], dtype=np.uint32)
    >>> mesh = MeshData(vertices=vertices, faces=faces, name="building_A")
    >>>
    >>> write_tileset_v1_0(
    ...     mesh,
    ...     "output/v10",
    ...     attributes={"height": np.array([15.0]), "name": ["building_A"]},
    ...     transform=ecef_transform(8.55, 47.37),
    ... )

    See Also
    --------
    write_tileset_v1_1 : 3D Tiles 1.1 writer (GLB + structural metadata).
    ecef_transform : Build a georeferenced placement matrix.
    """
    output_dir = Path(output_dir)
    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    mesh_list = normalize_mesh_input(meshes)
    columns = validate_and_classify(attributes or {}, len(mesh_list), no_data)

    ts, root = build_tileset("1.0", geometric_error, refine, transform)

    bv = write_b3dm_content(
        mesh_list,
        columns,
        up_axis,
        tile_dir / "tile_0.b3dm",
        precision_warning_threshold_m,
        bounding_volume_fn,
    )
    root.bounding_volume = bv
    root.content_uri = Path("tiles/tile_0.b3dm")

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
