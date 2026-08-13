"""Tests for transforms.py."""
import numpy as np
import pytest

from threedtiles_writer.transforms import (
    ecef_transform,
    geographic_to_geocentric,
    rotate_yup_to_zup,
    rotate_zup_to_yup,
)


def test_rotate_zup_to_yup_basic():
    # A z-up point (0,0,1) should map to y-up (0,1,0)
    pts = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    result = rotate_zup_to_yup(pts)
    np.testing.assert_allclose(result, [[0.0, 1.0, 0.0]], atol=1e-6)


def test_rotate_zup_to_yup_north():
    # (0,1,0) z-up (north) should map to (0,0,-1) in y-up (into screen)
    pts = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    result = rotate_zup_to_yup(pts)
    np.testing.assert_allclose(result, [[0.0, 0.0, -1.0]], atol=1e-6)


def test_rotate_preserves_x():
    pts = np.array([[3.0, 0.0, 0.0]], dtype=np.float32)
    result = rotate_zup_to_yup(pts)
    np.testing.assert_allclose(result, [[3.0, 0.0, 0.0]], atol=1e-6)


def test_rotate_zup_to_yup_preserves_float64_dtype():
    pts = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    result = rotate_zup_to_yup(pts)
    assert result.dtype == np.float64


def test_rotate_zup_to_yup_preserves_float32_dtype():
    pts = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    result = rotate_zup_to_yup(pts)
    assert result.dtype == np.float32


def test_rotate_yup_to_zup_preserves_float64_dtype():
    pts = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    result = rotate_yup_to_zup(pts)
    assert result.dtype == np.float64


def test_rotate_yup_to_zup_is_inverse_of_rotate_zup_to_yup():
    pts = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    result = rotate_yup_to_zup(rotate_zup_to_yup(pts))
    np.testing.assert_allclose(result, pts, atol=1e-9)


def test_rotate_zup_to_yup_float64_preserves_large_magnitude_precision():
    # A magnitude at which float32 can no longer represent the fractional part.
    val = 4_000_000.123456
    pts64 = np.array([[val, 0.0, 0.0]], dtype=np.float64)
    result64 = rotate_zup_to_yup(pts64)
    assert result64.dtype == np.float64
    np.testing.assert_allclose(result64, [[val, 0.0, 0.0]], atol=1e-9)

    pts32 = pts64.astype(np.float32)
    result32 = rotate_zup_to_yup(pts32)
    assert result32.dtype == np.float32
    # float32 cannot represent this value exactly -- precision is measurably lost.
    assert abs(float(result32[0, 0]) - val) > 1e-3


def test_geographic_to_geocentric_scalar_shape():
    p = geographic_to_geocentric(0.0, 0.0)
    assert p.shape == (3,)
    assert p.dtype == np.float64


def test_geographic_to_geocentric_array_shape():
    lats = np.array([0.0, 45.0, 90.0])
    lons = np.zeros(3)
    pts = geographic_to_geocentric(lats, lons)
    assert pts.shape == (3, 3)
    assert pts.dtype == np.float64


def test_geographic_to_geocentric_equator_prime_meridian():
    # At (lat=0, lon=0, h=0): x = WGS-84 semi-major axis, y = z = 0
    p = geographic_to_geocentric(0.0, 0.0)
    np.testing.assert_allclose(p, [6_378_137.0, 0.0, 0.0], atol=1e-3)


def test_geographic_to_geocentric_north_pole():
    # At (lat=90, lon=0, h=0): x = y = 0, z = WGS-84 semi-minor axis b
    b = 6_356_752.314_245  # WGS-84 semi-minor axis
    p = geographic_to_geocentric(90.0, 0.0)
    np.testing.assert_allclose(p, [0.0, 0.0, b], atol=1e-3)


def test_geographic_to_geocentric_height_offset():
    # Adding height_m=1000 should increase the radius by roughly 1000 m
    p0 = geographic_to_geocentric(45.0, 45.0, height_m=0.0)
    p1 = geographic_to_geocentric(45.0, 45.0, height_m=1000.0)
    np.testing.assert_allclose(np.linalg.norm(p1 - p0), 1000.0, atol=1e-3)


def test_geographic_to_geocentric_matches_ecef_transform_origin():
    # The translation column of ecef_transform must equal geographic_to_geocentric
    lon, lat, h = 8.55, 47.37, 500.0
    T = ecef_transform(lon, lat, h)
    origin = geographic_to_geocentric(lat, lon, h)
    np.testing.assert_allclose(T[:3, 3], origin, atol=1e-6)


def test_geographic_to_geocentric_broadcasts():
    # (n,) lat with scalar lon → (n, 3)
    lats = np.linspace(-90.0, 90.0, 7)
    pts = geographic_to_geocentric(lats, 0.0)
    assert pts.shape == (7, 3)


def test_ecef_transform_is_4x4():
    m = ecef_transform(8.55, 47.37)  # Zurich, roughly
    assert m.shape == (4, 4)
    assert m.dtype == np.float64


def test_ecef_transform_origin_not_zero():
    m = ecef_transform(8.55, 47.37)
    # The translation column (last column after transpose) should be non-zero
    translation = m[:3, 3]
    assert np.linalg.norm(translation) > 1e6  # ECEF distances are in millions of m


def test_ecef_transform_orthonormal_rotation():
    m = ecef_transform(0.0, 0.0)
    R = m[:3, :3]
    # Columns of R should be orthonormal
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
