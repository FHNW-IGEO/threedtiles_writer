"""Input mesh model and conversion adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import pygltflib

from .exceptions import InvalidMeshError

MeshLike = Any  # MeshData | trimesh.Trimesh | tuple[ndarray, ndarray]


@dataclass
class MeshData:
    """A single triangulated mesh representing one feature in the output tileset.

    One ``MeshData`` object = one feature (one row in the attribute table, one
    batch ID in B3DM, one feature ID in GLB).

    Parameters
    ----------
    vertices : numpy.ndarray
        Vertex positions, shape ``(n, 3)``, dtype ``float64``.  Coordinates
        must be in the local frame of the tileset (z-up by default; set
        ``up_axis="y"`` in the writer functions if your data is already y-up).
        Held as float64 through the whole pipeline (mesh edits, tile-transform
        recentering, ``bake_transform``); only cast to the glTF-mandated
        float32 at the very end, by the content writers, which warn if that
        final cast measurably loses precision (see
        :func:`~threedtiles_writer.tiling.to_float32_checked`).
    faces : numpy.ndarray
        Triangle indices, shape ``(m, 3)``, integer dtype.  Each row is a
        triangle referencing three rows of ``vertices``.
    normals : numpy.ndarray, optional
        Per-vertex normals, shape ``(n, 3)``, dtype ``float32``.  If ``None``,
        no normals are written to the tile payload unless you call
        :meth:`with_normals` first.
    uvs : numpy.ndarray, optional
        Texture coordinates, shape ``(n, 2)``, dtype ``float32``.
    material : pygltflib.Material, optional
        glTF material applied to the mesh.
    texture_uri : str, optional
        URI / relative path to a texture image referenced by ``material``.
    name : str, optional
        Human-readable label stored in the glTF mesh node.

    Raises
    ------
    InvalidMeshError
        If ``vertices`` is not shape ``(n, 3)``, ``faces`` is not shape
        ``(m, 3)``, or ``normals`` / ``uvs`` have incompatible shapes.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import MeshData
    >>> vertices = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]], dtype=np.float32)
    >>> faces = np.array([[0, 1, 2]], dtype=np.uint32)
    >>> mesh = MeshData(vertices=vertices, faces=faces, name="triangle")
    """

    vertices: npt.NDArray[np.float64]
    faces: npt.NDArray[np.uint32]
    normals: npt.NDArray[np.float32] | None = None
    uvs: npt.NDArray[np.float32] | None = None
    material: pygltflib.Material | None = None
    texture_uri: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.uint32)

        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise InvalidMeshError(
                f"vertices must be (n, 3); got shape {self.vertices.shape}"
            )
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise InvalidMeshError(
                f"faces must be (m, 3); got shape {self.faces.shape}"
            )
        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float32)
            if self.normals.shape != self.vertices.shape:
                raise InvalidMeshError(
                    f"normals shape {self.normals.shape} must match vertices {self.vertices.shape}"
                )
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float32)
            if (
                self.uvs.ndim != 2
                or self.uvs.shape[1] != 2
                or self.uvs.shape[0] != len(self.vertices)
            ):
                raise InvalidMeshError(
                    f"uvs must be (n, 2) matching vertex count; got {self.uvs.shape}"
                )

    def compute_normals(self) -> npt.NDArray[np.float32]:
        """Compute smooth per-vertex normals by area-weighting face normals.

        The result is suitable for Gouraud shading.  Each vertex normal is the
        normalised sum of the face normals of all triangles that share that
        vertex, weighted by triangle area (the cross-product magnitude).

        Returns
        -------
        numpy.ndarray
            Per-vertex normals, shape ``(n, 3)``, dtype ``float32``,
            unit-length.

        Examples
        --------
        >>> mesh = MeshData(vertices=v, faces=f)
        >>> normals = mesh.compute_normals()
        """
        v = self.vertices
        f = self.faces
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0).astype(np.float32)

        normals = np.zeros_like(v)
        for i in range(3):
            np.add.at(normals, f[:, i], face_normals)

        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (normals / norms).astype(np.float32)

    def with_normals(self) -> "MeshData":
        """Return a copy of this mesh with normals guaranteed to be set.

        If :attr:`normals` is already set the same object is returned
        unchanged.  Otherwise :meth:`compute_normals` is called and a new
        ``MeshData`` with the computed normals is returned.

        Returns
        -------
        MeshData
            This mesh (if normals already set) or a new instance with computed
            normals.

        Examples
        --------
        >>> mesh_with_n = mesh.with_normals()
        >>> assert mesh_with_n.normals is not None
        """
        if self.normals is not None:
            return self
        from dataclasses import replace

        return replace(self, normals=self.compute_normals())


def as_mesh_data(obj: MeshLike) -> MeshData:
    """Convert various mesh representations to :class:`MeshData`.

    Parameters
    ----------
    obj : MeshData or trimesh.Trimesh or tuple
        Accepted input types:

        * :class:`MeshData` — returned as-is.
        * ``trimesh.Trimesh`` — vertex normals and UV coordinates are extracted
          when available (requires the ``trimesh`` extra).
        * ``(vertices, faces)`` tuple — arrays of shape ``(n, 3)`` and
          ``(m, 3)``.
        * ``(vertices, faces, normals)`` tuple.

    Returns
    -------
    MeshData
        The converted mesh.

    Raises
    ------
    InvalidMeshError
        If ``obj`` is not a recognised type.

    Examples
    --------
    >>> import numpy as np
    >>> mesh = as_mesh_data((np.ones((4, 3), dtype=np.float32),
    ...                      np.array([[0,1,2],[0,2,3]], dtype=np.uint32)))
    """
    if isinstance(obj, MeshData):
        return obj

    try:
        import trimesh  # type: ignore[import]

        if isinstance(obj, trimesh.Trimesh):
            normals = (
                np.asarray(obj.vertex_normals, dtype=np.float32)
                if obj.vertex_normals is not None
                and len(obj.vertex_normals) > 0
                else None
            )
            uvs = None
            if (
                hasattr(obj, "visual")
                and hasattr(obj.visual, "uv")
                and obj.visual.uv is not None
            ):
                try:
                    uvs = np.asarray(obj.visual.uv, dtype=np.float32)
                except Exception:
                    pass
            return MeshData(
                vertices=np.asarray(obj.vertices, dtype=np.float64),
                faces=np.asarray(obj.faces, dtype=np.uint32),
                normals=normals,
                uvs=uvs,
                name=(
                    getattr(obj, "metadata", {}).get("name")
                    if hasattr(obj, "metadata")
                    else None
                ),
            )
    except ImportError:
        pass

    if isinstance(obj, (tuple, list)) and len(obj) >= 2:
        vertices, faces = obj[0], obj[1]
        normals = obj[2] if len(obj) > 2 else None
        return MeshData(
            vertices=np.asarray(vertices, dtype=np.float64),
            faces=np.asarray(faces, dtype=np.uint32),
            normals=(
                np.asarray(normals, dtype=np.float32)
                if normals is not None
                else None
            ),
        )

    raise InvalidMeshError(
        f"Cannot convert {type(obj).__name__} to MeshData. "
        "Pass a MeshData, trimesh.Trimesh, or (vertices, faces) tuple."
    )


def normalize_mesh_input(
    meshes: MeshLike | Sequence[MeshLike],
) -> list[MeshData]:
    """Normalise any supported mesh input to a ``list[MeshData]``.

    Handles single-mesh inputs (``MeshData``, ``trimesh.Trimesh``, a
    ``(vertices, faces)`` tuple) as well as lists / sequences of any of the
    above.

    Parameters
    ----------
    meshes : MeshData or trimesh.Trimesh or tuple or list
        A single mesh or a list of meshes in any form accepted by
        :func:`as_mesh_data`.

    Returns
    -------
    list of MeshData
        At least one element; the order of the input is preserved.

    Raises
    ------
    InvalidMeshError
        If any element cannot be converted to :class:`MeshData`.
    """
    if isinstance(meshes, MeshData):
        return [meshes]

    try:
        import trimesh  # type: ignore[import]

        if isinstance(meshes, trimesh.Trimesh):
            return [as_mesh_data(meshes)]
    except ImportError:
        pass

    if isinstance(meshes, (tuple, list)):
        # Distinguish a bare (vertices, faces) pair from a list of meshes.
        if (
            len(meshes) >= 2
            and isinstance(meshes[0], np.ndarray)
            and isinstance(meshes[1], np.ndarray)
        ):
            return [as_mesh_data(meshes)]
        return [as_mesh_data(m) for m in meshes]

    return [as_mesh_data(meshes)]
