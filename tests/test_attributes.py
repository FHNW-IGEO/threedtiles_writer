"""Tests for attributes.py."""
import numpy as np
import pytest

from threedtiles_writer.attributes import classify_column, validate_and_classify
from threedtiles_writer.exceptions import InvalidAttributesError


def test_classify_numeric_scalar():
    col = classify_column("height", np.array([1.0, 2.0], dtype=np.float32), 2)
    assert col.kind == "numeric_scalar"
    assert col.component_type == "FLOAT32"
    assert col.semantic_type == "SCALAR"


def test_classify_numeric_vec3():
    data = np.ones((3, 3), dtype=np.float64)
    col = classify_column("pos", data, 3)
    assert col.kind == "numeric_vec"
    assert col.semantic_type == "VEC3"
    assert col.component_type == "FLOAT64"


def test_classify_string():
    col = classify_column("name", ["a", "b", "c"], 3)
    assert col.kind == "string"


def test_classify_bool_list():
    col = classify_column("flag", [True, False, True], 3)
    assert col.kind == "boolean"


def test_classify_mixed_json():
    col = classify_column("misc", [{"x": 1}, {"x": 2}], 2)
    assert col.kind == "json"


def test_wrong_length_raises():
    with pytest.raises(InvalidAttributesError, match="3 values; expected 2"):
        classify_column("x", [1, 2, 3], 2)


def test_validate_and_classify_empty():
    result = validate_and_classify({}, 5)
    assert result == []


def test_validate_and_classify_multiple():
    attrs = {
        "height": np.array([1.0, 2.0], dtype=np.float32),
        "name": ["a", "b"],
    }
    cols = validate_and_classify(attrs, 2)
    assert len(cols) == 2
    names = {c.name for c in cols}
    assert names == {"height", "name"}
