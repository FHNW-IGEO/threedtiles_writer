"""Coordinate-system helpers for 3D Tiles compliance.

Coordinate conventions
----------------------
**Tileset CRS** (used for bounding volumes and ``tile.transform``)
    Right-handed, **z-up**.  For georeferenced tilesets this is ECEF
    (EPSG:4978), measured in metres.

**glTF payload CRS** (used inside every ``.b3dm`` and ``.glb`` file)
    Right-handed, **y-up** — the glTF 2.0 default.  The 3D Tiles runtime
    applies an implicit y-up → z-up correction when rendering, so any geometry
    stored in a glTF must already be in y-up.

When input meshes are in z-up (``up_axis="z"``, the default), the writers in
this package rotate vertices and normals to y-up before writing the glTF
payload.  Bounding volumes are always computed in the original z-up frame.

Module-level constants
----------------------
``_WGS84_A``
    WGS-84 semi-major axis in metres (6 378 137.0 m).
``_WGS84_F``
    WGS-84 flattening (1 / 298.257 223 563).
``_WGS84_E2``
    WGS-84 first eccentricity squared (2f − f²).
``_R_ZUP_TO_YUP``
    3×3 orthonormal rotation matrix mapping z-up vectors to y-up.
``_R_YUP_TO_ZUP``
    Transpose (inverse) of ``_R_ZUP_TO_YUP``.
"""

from __future__ import annotations

import math
from typing import TypeVar

import numpy as np
import numpy.typing as npt

# WGS-84 ellipsoid parameters
_WGS84_A = 6_378_137.0
_WGS84_F = 1.0 / 298.257_223_563
_WGS84_E2 = 2 * _WGS84_F - _WGS84_F * _WGS84_F

# 3×3 rotation: z-up → y-up  (applied as  v_yup = R @ v_zup,  v column vector)
# x' = x,  y' = z,  z' = -y
_R_ZUP_TO_YUP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float32,
)

_R_YUP_TO_ZUP = _R_ZUP_TO_YUP.T.astype(np.float32)


_F = TypeVar("_F", bound=np.floating)


def rotate_zup_to_yup(
    vecs: npt.NDArray[_F],
) -> npt.NDArray[_F]:
    """Rotate an (n, 3) z-up array to y-up for glTF storage.

    Applies ``R @ v`` for each column vector ``v``.  Use for both vertex
    positions and normals; unit length is preserved (rotation is orthonormal).

    The 3D Tiles runtime applies the inverse rotation at render time, so
    calling this function is required when storing z-up geometry in a glTF
    payload.

    The output dtype matches the input's (float64 in, float64 out; float32 in,
    float32 out) -- this preserves full precision for tile-local vertex
    positions (typically float64) while leaving already-bounded normals
    (typically float32) unchanged.

    Parameters
    ----------
    vecs : numpy.ndarray
        Shape ``(n, 3)``, in z-up.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, 3)``, same dtype as ``vecs``, in y-up.

    Examples
    --------
    >>> import numpy as np
    >>> pts = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    >>> rotate_zup_to_yup(pts)
    array([[0., 1., 0.]], dtype=float32)
    """
    return (_R_ZUP_TO_YUP @ vecs.T).T.astype(vecs.dtype)


def rotate_yup_to_zup(
    vecs: npt.NDArray[_F],
) -> npt.NDArray[_F]:
    """Rotate an (n, 3) y-up array to z-up (the inverse of :func:`rotate_zup_to_yup`).

    Use this for content stored directly in the tileset CRS (e.g. PNTS point
    positions) when the *input* is y-up.  Unlike glTF payloads, PNTS positions
    are not subject to the runtime y-up correction, so y-up input must be
    rotated into z-up at write time.

    The output dtype matches the input's; see :func:`rotate_zup_to_yup`.

    Parameters
    ----------
    vecs : numpy.ndarray
        Shape ``(n, 3)``, in y-up.

    Returns
    -------
    numpy.ndarray
        Shape ``(n, 3)``, same dtype as ``vecs``, in z-up.
    """
    return (_R_YUP_TO_ZUP @ vecs.T).T.astype(vecs.dtype)


def identity_transform() -> npt.NDArray[np.float64]:
    """Return a 4×4 column-major identity transform matrix.

    Use this as the ``transform`` argument to the writer functions when your
    meshes are already positioned in tileset CRS and no georeferencing is
    needed.

    Returns
    -------
    numpy.ndarray
        Shape ``(4, 4)``, dtype ``float64``.
    """
    return np.eye(4, dtype=np.float64)


def geographic_to_geocentric(
    lat_deg: npt.ArrayLike,
    lon_deg: npt.ArrayLike,
    height_m: npt.ArrayLike = 0.0,
) -> npt.NDArray[np.float64]:
    """Convert geographic coordinates to ECEF Cartesian (WGS-84).

    Fully vectorised: accepts scalars or numpy arrays of any broadcastable
    shape.  The last axis of the output contains the three ECEF components
    ``[X, Y, Z]``.

    Parameters
    ----------
    lat_deg : array-like
        Geodetic latitude in decimal degrees (positive = north).
    lon_deg : array-like
        Geodetic longitude in decimal degrees (positive = east).
    height_m : array-like, optional
        Ellipsoidal height above WGS-84 in metres.  Defaults to ``0.0``.

    Returns
    -------
    numpy.ndarray
        dtype ``float64``.  Shape is the broadcast shape of the inputs with a
        trailing size-3 axis appended:

        * scalar inputs → ``(3,)``
        * 1-D inputs of length *n* → ``(n, 3)``
        * 2-D inputs of shape ``(m, n)`` → ``(m, n, 3)``

    Examples
    --------
    >>> import numpy as np
    >>> from threedtiles_writer.transforms import geographic_to_geocentric
    >>> p = geographic_to_geocentric(0.0, 0.0)          # equator / prime meridian
    >>> round(p[0])
    6378137
    >>> pts = geographic_to_geocentric(np.array([0.0, 90.0]), np.array([0.0, 0.0]))
    >>> pts.shape
    (2, 3)
    """
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    h = np.asarray(height_m, dtype=np.float64)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)

    N = _WGS84_A / np.sqrt(1.0 - _WGS84_E2 * sin_lat**2)

    x = (N + h) * cos_lat * np.cos(lon)
    y = (N + h) * cos_lat * np.sin(lon)
    z = (N * (1.0 - _WGS84_E2) + h) * sin_lat

    return np.stack([x, y, z], axis=-1)


def ecef_transform(
    lon_deg: float,
    lat_deg: float,
    height_m: float = 0.0,
) -> npt.NDArray[np.float64]:
    """Build a 4×4 column-major ECEF placement matrix for a local ENU frame.

    The returned matrix places a local **east-north-up** (z-up) coordinate
    frame at the given geodetic position on the WGS-84 ellipsoid.  Pass it as
    the ``transform`` argument to a writer function so that local-coordinate
    meshes are rendered at the correct position on the globe.

    The matrix encodes:

    * **Rotation** — the three columns of the 3×3 upper-left submatrix are the
      ECEF unit vectors pointing east, north, and up at the target location.
    * **Translation** — the fourth column is the ECEF origin of the local
      frame, equal to ``geographic_to_geocentric(lat_deg, lon_deg, height_m)``.

    Parameters
    ----------
    lon_deg : float
        Geodetic longitude in decimal degrees (positive = east).
    lat_deg : float
        Geodetic latitude in decimal degrees (positive = north).
    height_m : float, optional
        Ellipsoidal height above WGS-84 in metres.  Defaults to ``0.0``
        (on the ellipsoid surface).

    Returns
    -------
    numpy.ndarray
        Shape ``(4, 4)``, dtype ``float64``, column-major ECEF placement
        matrix.  Pass directly to the ``transform`` parameter of
        :func:`~threedtiles_writer.write_tileset_v1_0` or
        :func:`~threedtiles_writer.write_tileset_v1_1`.

    Notes
    -----
    The matrix is stored in *row-major* order internally (as numpy arrays
    always are) but represents a *column-major* transform as required by the
    3D Tiles ``tile.transform`` specification.  py3dtiles serialises it
    correctly via ``flatten("F")``.

    Examples
    --------
    >>> T = ecef_transform(8.55, 47.37)          # Zurich, roughly
    >>> T.shape
    (4, 4)
    >>> import numpy as np
    >>> np.linalg.norm(T[:3, :3], axis=0)        # columns are unit vectors
    array([1., 1., 1.])
    """
    lon = math.radians(lon_deg)
    lat = math.radians(lat_deg)

    origin = geographic_to_geocentric(lat_deg, lon_deg, height_m)

    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.array(
        [
            -math.sin(lat) * math.cos(lon),
            -math.sin(lat) * math.sin(lon),
            math.cos(lat),
        ]
    )
    up = np.array(
        [
            math.cos(lat) * math.cos(lon),
            math.cos(lat) * math.sin(lon),
            math.sin(lat),
        ]
    )

    m = np.eye(4, dtype=np.float64)
    m[0, :3] = east
    m[1, :3] = north
    m[2, :3] = up
    m[3, :3] = origin
    return m.T.astype(np.float64)


def matrix_to_column_major(m: np.ndarray) -> list[float]:
    """Flatten a 4×4 transform matrix to a 16-element column-major list.

    This is the format expected by ``tileset.json``'s ``tile.transform`` field
    (a JSON array of 16 floats in column-major order).

    Parameters
    ----------
    m : numpy.ndarray
        Either a ``(4, 4)`` matrix — reordered to column-major (Fortran) order —
        or an already-flat ``(16,)`` array, which is assumed to be in
        column-major order already and returned unchanged.

    Returns
    -------
    list of float
        16 elements in column-major (Fortran) order.

    Raises
    ------
    ValueError
        If ``m`` is not shape ``(4, 4)`` or ``(16,)``.
    """
    m = np.asarray(m)
    if m.shape == (4, 4):
        return m.flatten(order="F").tolist()
    if m.shape == (16,):
        return m.tolist()
    raise ValueError(
        f"Expected a (4, 4) matrix or a flat (16,) array; got shape {m.shape}."
    )
