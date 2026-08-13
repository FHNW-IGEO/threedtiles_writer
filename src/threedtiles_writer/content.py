"""Tile content payloads: the geometry a :class:`~threedtiles_writer.TileNode` carries.

A :class:`TileContent` knows how to resolve itself to concrete feature data,
which file extension it needs for a given spec version, and how to write
itself out. :class:`~threedtiles_writer.tree.TileNode` holds at most one
:class:`TileContent` (its :attr:`~threedtiles_writer.tree.TileNode.content`)
and delegates all content-kind-specific behaviour to it -- adding a new
content kind (e.g. imagery, vector data) means adding a new :class:`TileContent`
subclass here, with no changes to :mod:`~threedtiles_writer.tree`'s traversal
or dispatch logic.

Two kinds are provided: :class:`MeshContent` (mesh geometry, eager or lazily
loaded) and :class:`PointCloudContent` (point-cloud geometry).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Literal

from .attributes import ColumnInfo
from .exceptions import UnsupportedVersionError
from .mesh import MeshData, MeshLike, normalize_mesh_input
from .pointcloud import (
    PointCloudData,
    PointCloudLike,
    normalize_pointcloud_input,
)
from .tiling import (
    DEFAULT_PRECISION_WARNING_THRESHOLD_M,
    SUPPORTED_VERSIONS,
    BoundingVolumeFn,
)
from .writers.writer_pnts import write_pnts_content
from .writers.writer_points_glb import write_points_glb_content
from .writers.writer_v10 import write_b3dm_content
from .writers.writer_v11 import write_glb_content

Version = Literal["1.0", "1.1"]
UpAxis = Literal["z", "y"]


def _versioned_extension(version: Version, binary: bool, v10_ext: str) -> str:
    """Return the tile-content file extension for a spec version.

    Parameters
    ----------
    version : {"1.0", "1.1"}
        Output spec version.
    binary : bool
        For ``version="1.1"`` only: ``True`` selects ``.glb``, ``False``
        selects ``.gltf``. Ignored for ``version="1.0"``.
    v10_ext : str
        Extension to use for ``version="1.0"`` (``".b3dm"`` or ``".pnts"``).

    Returns
    -------
    str
        The extension to use, including the leading dot.

    Raises
    ------
    UnsupportedVersionError
        If ``version`` is not ``"1.0"`` or ``"1.1"``.
    """
    if version == "1.1":
        return ".glb" if binary else ".gltf"
    if version == "1.0":
        return v10_ext
    raise UnsupportedVersionError(
        f"Unsupported 3D Tiles version {version!r}; expected one of {SUPPORTED_VERSIONS}."
    )


class TileContent(ABC):
    """Base class for a :class:`~threedtiles_writer.tree.TileNode`'s geometry payload.

    Subclasses own everything that varies by content kind: how to resolve to
    concrete feature data, which file extension a spec version needs, and how
    to write that data out.

    Attributes
    ----------
    label : str
        Human-readable plural noun for this content kind (e.g. ``"meshes"``),
        used only in :exc:`~threedtiles_writer.Tiles3dWriterError` messages
        when a node resolves to zero features.
    """

    label: ClassVar[str]

    @abstractmethod
    def resolve(self) -> list[Any]:
        """Resolve this payload to a list of concrete feature data.

        Returns
        -------
        list
            One entry per feature; empty when the payload carries no data.
        """

    @abstractmethod
    def extension(self, version: Version, binary: bool) -> str:
        """Return the tile-content file extension for this content kind.

        Parameters
        ----------
        version : {"1.0", "1.1"}
            Output spec version.
        binary : bool
            For ``version="1.1"`` only: ``True`` selects ``.glb``, ``False``
            selects ``.gltf``. Ignored for ``version="1.0"``.

        Returns
        -------
        str
            The extension to use, including the leading dot.
        """

    @abstractmethod
    def write(
        self,
        features: list[Any],
        columns: list[ColumnInfo],
        up_axis: UpAxis,
        out_path: Path,
        version: Version,
        precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
        bounding_volume_fn: BoundingVolumeFn | None = None,
    ) -> Any:
        """Write ``features`` to ``out_path`` and return the resulting bounding volume.

        Parameters
        ----------
        features : list
            The resolved feature data (as returned by :meth:`resolve`).
        columns : list of ColumnInfo
            Classified attribute columns, one per node attribute.
        up_axis : {"z", "y"}
            Coordinate convention of the input geometry.
        out_path : Path
            Full path (with extension) of the content file to write.
        version : {"1.0", "1.1"}
            Output spec version; selects the content writer.
        precision_warning_threshold_m : float, optional
            Warn if quantizing coordinates to the final float32 storage format
            loses more than this many metres of precision. ``None`` disables
            the check. See
            :func:`~threedtiles_writer.tiling.to_float32_checked`.
        bounding_volume_fn : callable, optional
            Strategy used to compute this tile's bounding volume. Defaults to
            :func:`~threedtiles_writer.tiling.compute_bounding_box` (AABB).

        Returns
        -------
        py3dtiles.tileset.BoundingVolumeBox
            Bounding volume in tileset CRS (z-up).
        """


@dataclass(eq=False)
class MeshContent(TileContent):
    """Mesh geometry for a tile, eager or lazily loaded.

    Parameters
    ----------
    meshes : MeshData or list of MeshData or tuple, optional
        Eager mesh geometry. Each mesh becomes one feature (one ``_BATCHID`` /
        ``_FEATURE_ID_0``). Accepts anything
        :func:`~threedtiles_writer.normalize_mesh_input` understands.
    load : callable, optional
        Lazy mesh geometry: a zero-argument callable returning the same kinds
        of value as :attr:`meshes`. Invoked exactly once, when
        :meth:`resolve` is first called. Preferred over :attr:`meshes` when
        both are set.
    """

    meshes: MeshLike | list[MeshLike] | None = None
    load: Callable[[], MeshLike | list[MeshLike]] | None = None
    label: ClassVar[str] = "meshes"

    def resolve(self) -> list[MeshData]:
        """Resolve to a list of :class:`~threedtiles_writer.MeshData`.

        Evaluates :attr:`load` if present (preferred), otherwise normalises
        :attr:`meshes`.

        Returns
        -------
        list of MeshData
            One entry per feature; empty when neither :attr:`load` nor
            :attr:`meshes` is set.
        """
        if self.load is not None:
            return normalize_mesh_input(self.load())
        if self.meshes is not None:
            return normalize_mesh_input(self.meshes)
        return []

    def extension(self, version: Version, binary: bool) -> str:
        """See :meth:`TileContent.extension`; ``".b3dm"`` for 1.0."""
        return _versioned_extension(version, binary, ".b3dm")

    def write(
        self,
        features: list[MeshData],
        columns: list[ColumnInfo],
        up_axis: UpAxis,
        out_path: Path,
        version: Version,
        precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
        bounding_volume_fn: BoundingVolumeFn | None = None,
    ) -> Any:
        """See :meth:`TileContent.write`; dispatches to the GLB or B3DM writer."""
        if version == "1.1":
            return write_glb_content(
                features,
                columns,
                up_axis,
                out_path,
                precision_warning_threshold_m,
                bounding_volume_fn,
            )
        if version == "1.0":
            return write_b3dm_content(
                features,
                columns,
                up_axis,
                out_path,
                precision_warning_threshold_m,
                bounding_volume_fn,
            )
        raise UnsupportedVersionError(
            f"Unsupported 3D Tiles version {version!r}; expected one of {SUPPORTED_VERSIONS}."
        )


@dataclass(eq=False)
class PointCloudContent(TileContent):
    """Point-cloud geometry for a tile.

    Parameters
    ----------
    pointclouds : PointCloudData or list or tuple, optional
        Point-cloud content for this tile. Each cloud becomes one feature.
        Accepts anything :func:`~threedtiles_writer.normalize_pointcloud_input`
        understands.
    """

    pointclouds: PointCloudLike | list[PointCloudLike] | None = None
    label: ClassVar[str] = "point clouds"

    def resolve(self) -> list[PointCloudData]:
        """Resolve to a list of :class:`~threedtiles_writer.PointCloudData`.

        Returns
        -------
        list of PointCloudData
            One entry per feature; empty when :attr:`pointclouds` is not set.
        """
        if self.pointclouds is not None:
            return normalize_pointcloud_input(self.pointclouds)
        return []

    def extension(self, version: Version, binary: bool) -> str:
        """See :meth:`TileContent.extension`; ``".pnts"`` for 1.0."""
        return _versioned_extension(version, binary, ".pnts")

    def write(
        self,
        features: list[PointCloudData],
        columns: list[ColumnInfo],
        up_axis: UpAxis,
        out_path: Path,
        version: Version,
        precision_warning_threshold_m: float | None = DEFAULT_PRECISION_WARNING_THRESHOLD_M,
        bounding_volume_fn: BoundingVolumeFn | None = None,
    ) -> Any:
        """See :meth:`TileContent.write`; dispatches to the GLB-points or PNTS writer."""
        if version == "1.0":
            return write_pnts_content(
                features,
                columns,
                up_axis,
                out_path,
                precision_warning_threshold_m,
                bounding_volume_fn,
            )
        if version == "1.1":
            return write_points_glb_content(
                features,
                columns,
                up_axis,
                out_path,
                precision_warning_threshold_m,
                bounding_volume_fn,
            )
        raise UnsupportedVersionError(
            f"Unsupported 3D Tiles version {version!r}; expected one of {SUPPORTED_VERSIONS}."
        )
