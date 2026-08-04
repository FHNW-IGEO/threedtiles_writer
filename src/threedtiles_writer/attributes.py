"""Attribute table validation and type classification.

Converts a column-oriented ``{name: values}`` dict into a list of
:class:`ColumnInfo` objects that carry the canonical dtype, semantic type, and
storage kind needed by the 1.0 (Batch Table) and 1.1 (property table) writers.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from .exceptions import InvalidAttributesError, UnsupportedAttributeTypeError

_DTYPE_TO_COMPONENT: dict[type, str] = {
    np.int8: "INT8",
    np.int16: "INT16",
    np.int32: "INT32",
    np.int64: "INT64",
    np.uint8: "UINT8",
    np.uint16: "UINT16",
    np.uint32: "UINT32",
    np.uint64: "UINT64",
    np.float32: "FLOAT32",
    np.float64: "FLOAT64",
}

_VEC_TYPES = {2: "VEC2", 3: "VEC3", 4: "VEC4"}


class ColumnInfo:
    """Classification of a single attribute column.

    Produced by :func:`classify_column` and consumed by the tile writers.

    Parameters
    ----------
    name : str
        Property name as it will appear in tileset metadata.
    kind : str
        Storage kind: one of ``"numeric_scalar"``, ``"numeric_vec"``,
        ``"string"``, ``"boolean"``, or ``"json"``.
        ``"json"`` columns are written to the Batch Table JSON header in 3D
        Tiles 1.0 but are **not** supported in 3D Tiles 1.1 structural
        metadata.
    component_type : str or None
        3D Tiles component type string (e.g. ``"FLOAT32"``, ``"INT32"``).
        ``None`` for non-numeric kinds.
    semantic_type : str or None
        3D Tiles semantic type string: ``"SCALAR"``, ``"VEC2"``, ``"VEC3"``,
        ``"VEC4"``, or ``"STRING"`` / ``None`` for non-numeric kinds.
    data : numpy.ndarray or list
        The coerced column data, length == number of features.
    no_data : int, float, bool, or None
        no_data_value (in ``data``'s own type) marking a feature as "no
        data" for this property, written to the ``EXT_structural_metadata``
        schema as ``noData``. ``None`` (default) means every value is real.
        Only meaningful for numeric kinds; 3D Tiles 1.0 Batch Tables have no
        ``noData`` concept, so it's ignored there (the no_data_value still
        round trips as an ordinary value).

    Attributes
    ----------
    name, kind, component_type, semantic_type, data, no_data
        As described in *Parameters*.
    """

    __slots__ = ("name", "kind", "component_type", "semantic_type", "data", "no_data")

    def __init__(
        self,
        name: str,
        kind: str,
        component_type: str | None,
        semantic_type: str | None,
        data: npt.NDArray | list,
        no_data: int | float | bool | None = None,
    ) -> None:
        self.name = name
        self.kind = kind
        self.component_type = component_type
        self.semantic_type = semantic_type
        self.data = data
        self.no_data = no_data


def classify_column(
    name: str,
    values: Any,
    expected_len: int,
    no_data: int | float | None = None,
) -> ColumnInfo:
    """Classify and coerce a single attribute column.

    Determines the most appropriate storage kind and dtype for ``values`` and
    returns a :class:`ColumnInfo` with normalised data.

    The mapping rules are:

    * ``numpy.ndarray`` with integer or float dtype, 1-D → ``"numeric_scalar"``
    * ``numpy.ndarray`` with integer or float dtype, 2-D ``(n, 2–4)`` →
      ``"numeric_vec"``
    * ``numpy.ndarray`` with boolean dtype → ``"boolean"``
    * ``list[str]`` → ``"string"``
    * ``list[bool]`` → ``"boolean"``
    * ``list[int | float]`` → ``"numeric_scalar"`` (coerced to ``float64``)
    * Mixed / nested Python objects → ``"json"``

    Parameters
    ----------
    name : str
        Column name (used in error messages).
    values : array-like
        The column values; must be iterable with ``len(values) == expected_len``.
    expected_len : int
        Expected number of rows (= number of features / meshes).
    no_data : int or float, optional
        no_data_value (already present in ``values``, in the column's own
        type) marking "no data" for this property. Only applied when the
        column classifies as ``"numeric_scalar"`` or ``"numeric_vec"``;
        ignored otherwise. See :attr:`ColumnInfo.no_data`.

    Returns
    -------
    ColumnInfo
        Classified column with coerced data.

    Raises
    ------
    InvalidAttributesError
        If ``len(values) != expected_len``.
    UnsupportedAttributeTypeError
        If a numeric array has more than 4 columns or an unsupported number of
        dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> col = classify_column("height", np.array([10.0, 20.0], dtype=np.float32), 2)
    >>> col.kind
    'numeric_scalar'
    >>> col.component_type
    'FLOAT32'
    """
    arr = None

    if isinstance(values, np.ndarray):
        arr = values
    else:
        try:
            candidate = np.asarray(values)
            if candidate.dtype.kind in ("i", "u", "f", "b"):
                arr = candidate
        except (ValueError, TypeError):
            pass

    if arr is not None:
        if len(arr) != expected_len:
            raise InvalidAttributesError(
                f"Column '{name}' has {len(arr)} values; expected {expected_len}."
            )

        if arr.dtype.kind == "b":
            return ColumnInfo(name, "boolean", None, "SCALAR", arr.astype(bool).tolist())

        if arr.dtype.kind in ("i", "u", "f"):
            if arr.ndim == 1:
                comp = _dtype_to_component(arr.dtype)
                return ColumnInfo(
                    name, "numeric_scalar", comp, "SCALAR",
                    arr.astype(arr.dtype, copy=False),
                    no_data,
                )
            if arr.ndim == 2 and arr.shape[1] in _VEC_TYPES:
                comp = _dtype_to_component(arr.dtype)
                sem = _VEC_TYPES[arr.shape[1]]
                return ColumnInfo(
                    name, "numeric_vec", comp, sem,
                    arr.astype(arr.dtype, copy=False),
                    no_data,
                )
            raise UnsupportedAttributeTypeError(
                f"Column '{name}': numeric arrays must be 1-D or 2-D with 2–4 columns; "
                f"got shape {arr.shape}."
            )

    raw = list(values) if not isinstance(values, list) else values
    if len(raw) != expected_len:
        raise InvalidAttributesError(
            f"Column '{name}' has {len(raw)} values; expected {expected_len}."
        )

    if all(isinstance(v, str) for v in raw):
        return ColumnInfo(name, "string", None, "STRING", raw)

    if all(isinstance(v, bool) for v in raw):
        return ColumnInfo(name, "boolean", None, "SCALAR", raw)

    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        arr = np.asarray(raw, dtype=np.float64)
        return ColumnInfo(name, "numeric_scalar", "FLOAT64", "SCALAR", arr, no_data)

    return ColumnInfo(name, "json", None, None, raw)


def validate_and_classify(
    attributes: Mapping[str, Any],
    n_features: int,
    no_data: Mapping[str, int | float] | None = None,
) -> list[ColumnInfo]:
    """Validate and classify all columns in an attribute dict.

    Parameters
    ----------
    attributes : Mapping[str, array-like]
        Column-oriented attribute dictionary.  Keys are property names; values
        are sequences of length ``n_features``.  Pass an empty dict or
        ``None`` (caller converts) to write no metadata.
    n_features : int
        Expected number of rows in every column.
    no_data : Mapping[str, int | float], optional
        Per-column "no data" no_data_value, keyed by the same names as
        ``attributes``. A column with no entry here gets ``no_data=None``
        (no no_data_value). See :attr:`ColumnInfo.no_data`.

    Returns
    -------
    list of ColumnInfo
        One :class:`ColumnInfo` per key, in insertion order.

    Raises
    ------
    InvalidAttributesError
        If any column has the wrong number of values.
    UnsupportedAttributeTypeError
        If any column has an unsupported array shape.

    Examples
    --------
    >>> import numpy as np
    >>> cols = validate_and_classify(
    ...     {"height": np.array([10.0, 20.0]), "name": ["A", "B"]},
    ...     n_features=2,
    ... )
    >>> [c.name for c in cols]
    ['height', 'name']
    """
    if not attributes:
        return []
    return [
        classify_column(name, values, n_features, (no_data or {}).get(name))
        for name, values in attributes.items()
    ]


def _dtype_to_component(dtype: np.dtype) -> str:
    """Map a numpy dtype to a 3D Tiles / glTF componentType string.

    Parameters
    ----------
    dtype : numpy.dtype
        Input dtype.

    Returns
    -------
    str
        One of ``"INT8"``, ``"INT16"``, ``"INT32"``, ``"INT64"``,
        ``"UINT8"``, ``"UINT16"``, ``"UINT32"``, ``"UINT64"``,
        ``"FLOAT32"``, ``"FLOAT64"``.  Unsupported integer dtypes promote to
        ``"INT64"``; unsupported float dtypes promote to ``"FLOAT64"``.
    """
    key = dtype.type
    if key not in _DTYPE_TO_COMPONENT:
        if np.issubdtype(dtype, np.integer):
            return "INT64"
        return "FLOAT64"
    return _DTYPE_TO_COMPONENT[key]
