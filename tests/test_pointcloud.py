"""Tests for the PointCloudData model and adapters."""
import numpy as np
import pytest

from threedtiles_writer import (
    InvalidPointCloudError,
    PointCloudData,
    as_pointcloud_data,
    normalize_pointcloud_input,
)


def test_valid_cloud():
    pts = np.random.rand(10, 3).astype(np.float32)
    c = PointCloudData(positions=pts)
    assert len(c) == 10
    assert c.colors is None


def test_bad_positions_shape():
    with pytest.raises(InvalidPointCloudError):
        PointCloudData(positions=np.random.rand(10, 2).astype(np.float32))


def test_float_colors_scaled_to_uint8():
    pts = np.random.rand(5, 3).astype(np.float32)
    c = PointCloudData(positions=pts, colors=np.ones((5, 3), dtype=np.float32))
    assert c.colors.dtype == np.uint8
    assert c.colors.max() == 255


def test_rgba_colors_allowed():
    pts = np.random.rand(5, 3).astype(np.float32)
    c = PointCloudData(positions=pts, colors=np.zeros((5, 4), dtype=np.uint8))
    assert c.colors.shape == (5, 4)


def test_mismatched_colors_length():
    pts = np.random.rand(5, 3).astype(np.float32)
    with pytest.raises(InvalidPointCloudError):
        PointCloudData(positions=pts, colors=np.zeros((4, 3), dtype=np.uint8))


def test_mismatched_normals():
    pts = np.random.rand(5, 3).astype(np.float32)
    with pytest.raises(InvalidPointCloudError):
        PointCloudData(positions=pts, normals=np.zeros((4, 3), dtype=np.float32))


def test_attribute_length_validation():
    pts = np.random.rand(5, 3).astype(np.float32)
    with pytest.raises(InvalidPointCloudError):
        PointCloudData(positions=pts, attributes={"x": [1, 2, 3]})


def test_as_pointcloud_data_passthrough(simple_cloud):
    assert as_pointcloud_data(simple_cloud) is simple_cloud


def test_as_pointcloud_data_from_array():
    pts = np.random.rand(8, 3).astype(np.float32)
    c = as_pointcloud_data(pts)
    assert isinstance(c, PointCloudData)
    assert len(c) == 8


def test_as_pointcloud_data_from_tuple():
    pts = np.random.rand(8, 3).astype(np.float32)
    rgb = np.zeros((8, 3), dtype=np.uint8)
    c = as_pointcloud_data((pts, rgb))
    assert c.colors is not None


def test_as_pointcloud_data_invalid():
    with pytest.raises(InvalidPointCloudError):
        as_pointcloud_data("not a cloud")


def test_normalize_single_and_list(simple_cloud, two_clouds):
    assert len(normalize_pointcloud_input(simple_cloud)) == 1
    assert len(normalize_pointcloud_input(two_clouds)) == 2
    assert len(normalize_pointcloud_input(np.random.rand(4, 3).astype(np.float32))) == 1
