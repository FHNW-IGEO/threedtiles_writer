"""Input point-cloud model and conversion adapters.

A :class:`PointCloudData` is the point-cloud analogue of
:class:`~threedtiles_writer.MeshData`: a flat set of points with optional colours,
normals, and per-point attributes.  Unlike a mesh it has **no connectivity**
(no faces), so the writers emit ``POINTS`` primitives / PNTS tiles rather than
triangles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from .exceptions import InvalidPointCloudError

PointCloudLike = Any  # PointCloudData | (positions[, colors]) tuple | trimesh.PointCloud


@dataclass
class PointCloudData:
    """A set of points representing one source cloud in the output tileset.

    Parameters
    ----------
    positions : numpy.ndarray
        Point positions, shape ``(n, 3)``, dtype ``float64``.  Coordinates must
        be in the local frame of the tileset (z-up by default; set
        ``up_axis="y"`` in the writer functions if your data is already y-up).
        Held as float64 through the whole pipeline; only cast to the
        glTF/PNTS-mandated float32 at the very end, by the content writers,
        which warn if that final cast measurably loses precision (see
        :func:`~threedtiles_writer.tiling.to_float32_checked`).
    colors : numpy.ndarray, optional
        Per-point colours, shape ``(n, 3)`` (RGB) or ``(n, 4)`` (RGBA), dtype
        ``uint8``.  Float colours in ``[0, 1]`` are accepted and scaled to
        ``uint8``.
    normals : numpy.ndarray, optional
        Per-point normals, shape ``(n, 3)``, dtype ``float32``.
    attributes : Mapping[str, array-like], optional
        Per-point attribute columns.  Each value must have exactly ``n``
        elements — one per point.  Same type rules as the mesh writers.
    name : str, optional
        Human-readable label.

    Raises
    ------
    InvalidPointCloudError
        If ``positions`` is not shape ``(n, 3)``, or ``colors`` / ``normals`` /
        ``attributes`` have incompatible lengths.

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer import PointCloudData
    >>> pts = np.random.rand(100, 3).astype(np.float64)
    >>> rgb = (np.random.rand(100, 3) * 255).astype(np.uint8)
    >>> cloud = PointCloudData(positions=pts, colors=rgb, name="scan")
    """

    positions: npt.NDArray[np.float64]
    colors: npt.NDArray[np.uint8] | None = None
    normals: npt.NDArray[np.float32] | None = None
    attributes: Mapping[str, Any] | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise InvalidPointCloudError(
                f"positions must be (n, 3); got shape {self.positions.shape}"
            )
        n = len(self.positions)

        if self.colors is not None:
            colors = np.asarray(self.colors)
            if colors.dtype.kind == "f":
                # Float colours in [0, 1] -> uint8.
                colors = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
            else:
                colors = colors.astype(np.uint8)
            if colors.ndim != 2 or colors.shape[1] not in (3, 4) or len(colors) != n:
                raise InvalidPointCloudError(
                    f"colors must be (n, 3) or (n, 4) matching point count; got {colors.shape}"
                )
            self.colors = colors

        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float32)
            if self.normals.shape != self.positions.shape:
                raise InvalidPointCloudError(
                    f"normals shape {self.normals.shape} must match positions {self.positions.shape}"
                )

        if self.attributes is not None:
            for key, values in self.attributes.items():
                if len(values) != n:
                    raise InvalidPointCloudError(
                        f"attribute '{key}' has {len(values)} values; expected {n} (one per point)."
                    )

    def __len__(self) -> int:
        """Return the number of points in the cloud."""
        return len(self.positions)


def as_pointcloud_data(obj: PointCloudLike) -> PointCloudData:
    """Convert various point-cloud representations to :class:`PointCloudData`.

    Parameters
    ----------
    obj : PointCloudData or trimesh.PointCloud or tuple
        Accepted input types:

        * :class:`PointCloudData` — returned as-is.
        * ``trimesh.PointCloud`` — vertices and per-vertex colours are
          extracted (requires the ``trimesh`` extra).
        * ``(positions,)`` / ``(positions, colors)`` /
          ``(positions, colors, normals)`` tuple of numpy arrays.

    Returns
    -------
    PointCloudData
        The converted cloud.

    Raises
    ------
    InvalidPointCloudError
        If ``obj`` is not a recognised type.
    """
    if isinstance(obj, PointCloudData):
        return obj

    if isinstance(obj, np.ndarray):
        return PointCloudData(positions=np.asarray(obj, dtype=np.float64))

    try:
        import trimesh  # type: ignore[import]

        if isinstance(obj, trimesh.PointCloud):
            colors = None
            if getattr(obj, "colors", None) is not None and len(obj.colors) > 0:
                colors = np.asarray(obj.colors)
            return PointCloudData(
                positions=np.asarray(obj.vertices, dtype=np.float64),
                colors=colors,
            )
    except ImportError:
        pass

    if isinstance(obj, (tuple, list)):
        if len(obj) >= 1 and isinstance(obj[0], np.ndarray):
            positions = obj[0]
            colors = obj[1] if len(obj) > 1 and obj[1] is not None else None
            normals = obj[2] if len(obj) > 2 and obj[2] is not None else None
            return PointCloudData(
                positions=np.asarray(positions, dtype=np.float64),
                colors=colors,
                normals=normals,
            )

    raise InvalidPointCloudError(
        f"Cannot convert {type(obj).__name__} to PointCloudData. "
        "Pass a PointCloudData, trimesh.PointCloud, or (positions[, colors[, normals]]) tuple."
    )


def normalize_pointcloud_input(
    clouds: PointCloudLike | Sequence[PointCloudLike],
) -> list[PointCloudData]:
    """Normalise any supported point-cloud input to a ``list[PointCloudData]``.

    Handles single-cloud inputs (``PointCloudData``, ``trimesh.PointCloud``, a
    ``(positions[, colors])`` tuple) as well as lists / sequences of the above.

    Parameters
    ----------
    clouds : PointCloudData or trimesh.PointCloud or tuple or list
        A single cloud or a list of clouds in any form accepted by
        :func:`as_pointcloud_data`.

    Returns
    -------
    list of PointCloudData
        At least one element; input order is preserved.
    """
    if isinstance(clouds, PointCloudData):
        return [clouds]

    if isinstance(clouds, np.ndarray):
        return [as_pointcloud_data(clouds)]

    try:
        import trimesh  # type: ignore[import]

        if isinstance(clouds, trimesh.PointCloud):
            return [as_pointcloud_data(clouds)]
    except ImportError:
        pass

    if isinstance(clouds, (tuple, list)):
        # Distinguish a bare (positions[, colors]) tuple from a list of clouds.
        if len(clouds) >= 1 and isinstance(clouds[0], np.ndarray):
            return [as_pointcloud_data(clouds)]
        return [as_pointcloud_data(c) for c in clouds]

    return [as_pointcloud_data(clouds)]
