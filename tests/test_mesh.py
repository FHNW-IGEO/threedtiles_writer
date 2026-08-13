"""Tests for mesh.py."""
import numpy as np
import pytest

from threedtiles_writer import MeshData, as_mesh_data
from threedtiles_writer.exceptions import InvalidMeshError
from threedtiles_writer.mesh import normalize_mesh_input


def test_mesh_data_coerces_dtypes():
    v = np.ones((4, 3), dtype=np.float32)
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    m = MeshData(vertices=v, faces=f)
    assert m.vertices.dtype == np.float64
    assert m.faces.dtype == np.uint32


def test_mesh_data_invalid_vertex_shape():
    with pytest.raises(InvalidMeshError, match="vertices must be"):
        MeshData(vertices=np.ones((4, 4)), faces=np.zeros((1, 3), dtype=np.uint32))


def test_mesh_data_invalid_face_shape():
    with pytest.raises(InvalidMeshError, match="faces must be"):
        MeshData(vertices=np.ones((4, 3)), faces=np.zeros((1, 4), dtype=np.uint32))


def test_compute_normals(simple_tetrahedron):
    m = simple_tetrahedron.with_normals()
    assert m.normals is not None
    assert m.normals.shape == m.vertices.shape
    norms = np.linalg.norm(m.normals, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_as_mesh_data_from_tuple():
    v = np.ones((3, 3), dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.uint32)
    m = as_mesh_data((v, f))
    assert isinstance(m, MeshData)
    np.testing.assert_array_equal(m.vertices, v)


def test_normalize_mesh_input_single(simple_tetrahedron):
    result = normalize_mesh_input(simple_tetrahedron)
    assert len(result) == 1
    assert result[0] is simple_tetrahedron


def test_normalize_mesh_input_list(two_boxes):
    result = normalize_mesh_input(two_boxes)
    assert len(result) == 2
