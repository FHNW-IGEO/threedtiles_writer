"""3D Tiles 1.1 writer: GLB tile content + EXT_mesh_features / EXT_structural_metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pygltflib

from py3dtiles.tileset import TileSet
from py3dtiles.tileset.content.gltf import Gltf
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
from .metadata_gltf import inject_metadata


def _build_gltf_mesh(
    meshes: list[MeshData],
    up_axis: Literal["z", "y"],
    out_path: Path,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
) -> tuple[pygltflib.GLTF2, np.ndarray, np.ndarray]:
    """Assemble a ``pygltflib.GLTF2`` object from a group of meshes.

    Parameters
    ----------
    meshes : list of MeshData
        Meshes to combine into a single glTF mesh.
    up_axis : {"z", "y"}
        Input coordinate convention.  ``"z"`` triggers rotation to y-up.
    out_path : Path
        Destination file, used only to label a precision-loss warning.
    precision_warning_threshold_m : float, optional
        See :func:`~threedtiles_writer.tiling.to_float32_checked`.

    Returns
    -------
    gltf2 : pygltflib.GLTF2
        glTF object ready for metadata injection and GLB serialisation.
    vertices_zup : numpy.ndarray
        Shape ``(n, 3)``, dtype ``float64``, original z-up coordinates (used
        for bounding volume computation).
    feature_ids : numpy.ndarray
        Shape ``(n,)``, dtype ``uint32``, per-vertex feature indices.
    """
    vertices_zup, faces, normals_zup, uvs, feature_ids = concat_meshes(meshes)

    vertices: npt.NDArray[np.floating]
    if up_axis == "z":
        vertices = rotate_zup_to_yup(vertices_zup)
        normals = (
            rotate_zup_to_yup(normals_zup) if normals_zup is not None else None
        )
    else:
        vertices = vertices_zup
        normals = normals_zup

    vertices = to_float32_checked(
        vertices, str(out_path), precision_warning_threshold_m
    )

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
        name=meshes[0].name if len(meshes) == 1 else None,
    )

    from py3dtiles.tileset.content.gltf_utils import gltf_from_meshes

    gltf2: pygltflib.GLTF2 = gltf_from_meshes([gltf_mesh])

    return gltf2, vertices_zup, feature_ids


def write_glb_content(
    meshes: list[MeshData],
    columns: list[ColumnInfo],
    up_axis: Literal["z", "y"],
    out_path: Path,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> Any:
    """Build a glTF/GLB tile from meshes, write it to disk, and return its bounding volume.

    This is the reusable per-tile content writer shared by both the flat 1.1
    writer (:func:`write_tileset_v1_1`) and the hierarchical tree writer
    (:func:`~threedtiles_writer.write_tileset_tree`).

    Parameters
    ----------
    meshes : list of MeshData
        Meshes for this tile; each becomes one feature.
    columns : list of ColumnInfo
        Attribute columns **already sliced to these meshes** (length of every
        column == ``len(meshes)``).  Pass an empty list for no metadata.
    up_axis : {"z", "y"}
        Input coordinate convention.  ``"z"`` triggers rotation to y-up.
    out_path : Path
        Full path of the file to write.  The GLB-vs-glTF format is selected by
        the extension (``.glb`` → binary, otherwise JSON + companion ``.bin``).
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
    gltf2, vertices_zup, feature_ids = _build_gltf_mesh(
        meshes, up_axis, out_path, precision_warning_threshold_m
    )

    bv = (bounding_volume_fn or compute_bounding_box)(vertices_zup)

    if columns:
        gltf2 = inject_metadata(gltf2, feature_ids, columns, len(meshes))

    Gltf(gltf=gltf2).save_as(out_path)
    return bv


def write_tileset_v1_1(
    meshes: MeshLike | Sequence[MeshLike],
    output_dir: Path | str,
    attributes: Mapping[str, Any] | None = None,
    *,
    transform: np.ndarray | None = None,
    up_axis: Literal["z", "y"] = "z",
    geometric_error: float = 100.0,
    refine: Literal["REPLACE", "ADD"] = "REPLACE",
    binary: bool = True,
    overwrite: bool = False,
    no_data: Mapping[str, int | float] | None = None,
    precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    bounding_volume_fn: BoundingVolumeFn | None = None,
) -> TileSet:
    """Write a **3D Tiles 1.1** tileset (glTF + EXT_mesh_features / EXT_structural_metadata).

    All input meshes are written into a single tile.  Each mesh becomes one
    *feature* (one ``_FEATURE_ID_0`` entry in the glTF, one row in the property
    table).  The output directory will contain:

    * ``tileset.json`` — the tileset descriptor with ``asset.version = "1.1"``
    * ``tiles/tile_0.glb`` — the GLB tile when ``binary=True`` (default), or
      ``tiles/tile_0.gltf`` + ``tiles/tile_0.bin`` when ``binary=False``, with
      the glTF extensions ``EXT_mesh_features`` and ``EXT_structural_metadata``
      embedded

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

        * ``numpy.ndarray`` (1-D, dtype int/float) → ``SCALAR`` numeric column
        * ``numpy.ndarray`` (2-D, shape ``(n, 2–4)``) → ``VEC2/3/4`` column
        * ``list[str]`` → ``STRING`` column
        * ``list[bool]`` or bool ndarray → ``BOOLEAN`` column

        Mixed Python objects (``"json"`` kind) are **not** supported for 1.1
        structural metadata and will raise ``UnsupportedAttributeTypeError`` at
        write time.

    transform : numpy.ndarray, optional
        4×4 column-major placement matrix (``float64``).  Use
        :func:`~threedtiles_writer.ecef_transform` to generate a georeferenced
        matrix.  When ``None`` the tile has no explicit transform (identity).
    up_axis : {"z", "y"}, optional
        Coordinate convention of the input meshes.  ``"z"`` (default) means
        z-up; the writer rotates geometry to y-up before writing the GLB
        payload.  Pass ``"y"`` if your meshes are already y-up.
    geometric_error : float, optional
        Geometric error in metres for the root tile and the tileset.
        Defaults to ``100.0``.
    refine : {"REPLACE", "ADD"}, optional
        Tile refinement strategy.  ``"REPLACE"`` (default) replaces the parent
        with its children; ``"ADD"`` adds children on top of the parent.
    binary : bool, optional
        When ``True`` (default) write self-contained ``.glb`` files (GLB
        binary).  When ``False`` write ``.gltf`` JSON files, each accompanied
        by a ``.bin`` buffer file in the same ``tiles/`` directory.
    overwrite : bool, optional
        When ``True`` an existing ``tileset.json`` in ``output_dir`` is
        deleted before writing.  Raises :exc:`FileExistsError` when ``False``
        and the file already exists.
    no_data : Mapping[str, int | float], optional
        Per-column "no data" no_data_value, keyed by attribute name (e.g.
        ``{"egid": -1}``). Written to that property's
        ``EXT_structural_metadata`` schema entry as ``noData``. Only
        meaningful for numeric columns; the no_data_value itself is
        expected to already be present in the column data (this only adds
        the schema annotation, it does not substitute values).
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

    Notes
    -----
    Metadata extensions are listed in ``extensionsUsed`` but **not** in
    ``extensionsRequired``, so renderers that do not implement the extensions
    will still display the geometry.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import MeshData, write_tileset_v1_1, ecef_transform
    >>>
    >>> vertices = np.array([[0,0,0],[1,0,0],[0.5,1,0],[0.5,0.5,1]], dtype=np.float64)
    >>> faces    = np.array([[0,1,2],[0,1,3],[1,2,3],[0,2,3]], dtype=np.uint32)
    >>> mesh = MeshData(vertices=vertices, faces=faces, name="building_A")
    >>>
    >>> write_tileset_v1_1(
    ...     mesh,
    ...     "output/v11",
    ...     attributes={
    ...         "height":  np.array([15.0], dtype=np.float32),
    ...         "name":    ["building_A"],
    ...         "floors":  np.array([4], dtype=np.int32),
    ...     },
    ...     transform=ecef_transform(8.55, 47.37),
    ... )

    See Also
    --------
    write_tileset_v1_0 : 3D Tiles 1.0 writer (B3DM + Batch Table).
    ecef_transform : Build a georeferenced placement matrix.
    """
    output_dir = Path(output_dir)
    tile_dir = output_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)

    mesh_list = normalize_mesh_input(meshes)
    columns = validate_and_classify(attributes or {}, len(mesh_list), no_data)

    ts, root = build_tileset("1.1", geometric_error, refine, transform)

    fname = f"tile_0{'.glb' if binary else '.gltf'}"
    bv = write_glb_content(
        mesh_list,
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
