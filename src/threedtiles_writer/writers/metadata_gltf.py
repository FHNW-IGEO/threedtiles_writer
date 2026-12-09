"""Inject EXT_mesh_features and EXT_structural_metadata into a pygltflib.GLTF2 object.

Both extensions are part of the 3D Tiles 1.1 / glTF 3D Metadata specification:

* ``EXT_mesh_features`` — associates vertices with features via a
  ``_FEATURE_ID_n`` vertex attribute accessor.
* ``EXT_structural_metadata`` — stores a typed schema and per-feature property
  tables as buffer views inside the GLB binary blob.

Neither extension is supported natively by *pygltflib*; both are injected as
plain Python dicts in the ``extensions`` fields of the relevant glTF objects,
following the published CesiumGS JSON schemas.

References
----------
* EXT_mesh_features:
  https://github.com/CesiumGS/glTF/tree/3d-tiles-next/extensions/2.0/Vendor/EXT_mesh_features
* EXT_structural_metadata:
  https://github.com/CesiumGS/glTF/tree/3d-tiles-next/extensions/2.0/Vendor/EXT_structural_metadata
"""
from __future__ import annotations

import struct
from typing import Any

import numpy as np
import numpy.typing as npt
import pygltflib

from ..attributes import ColumnInfo


# ---------------------------------------------------------------------------
# Buffer-view helpers
# ---------------------------------------------------------------------------

def _append_buffer_view(
    gltf: pygltflib.GLTF2,
    data: bytes,
    byte_stride: int | None = None,
    target: int | None = None,
) -> int:
    """Append raw bytes to the GLB binary blob and register a BufferView.

    The blob is padded to a 4-byte boundary before appending so that all
    buffer views are naturally aligned, as required by the glTF specification.

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        The glTF object whose binary blob and ``bufferViews`` list are
        modified in-place.
    data : bytes
        The raw bytes to append.
    byte_stride : int, optional
        ``byteStride`` attribute on the BufferView (for interleaved data).
    target : int, optional
        glTF buffer target constant (e.g. ``pygltflib.ARRAY_BUFFER``).

    Returns
    -------
    int
        Index of the newly added BufferView in ``gltf.bufferViews``.
    """
    blob: bytes = gltf.binary_blob() if gltf.binary_blob() is not None else b""

    pad = (4 - len(blob) % 4) % 4
    blob = blob + b"\x00" * pad

    byte_offset = len(blob)
    blob = blob + data

    if not gltf.buffers:
        gltf.buffers = [pygltflib.Buffer(byteLength=0)]
    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(blob)

    bv = pygltflib.BufferView(
        buffer=0,
        byteOffset=byte_offset,
        byteLength=len(data),
    )
    if byte_stride is not None:
        bv.byteStride = byte_stride
    if target is not None:
        bv.target = target

    gltf.bufferViews.append(bv)
    return len(gltf.bufferViews) - 1


def _append_accessor(
    gltf: pygltflib.GLTF2,
    buffer_view_index: int,
    component_type: int,
    count: int,
    type_str: str,
    normalized: bool = False,
) -> int:
    """Append an Accessor to ``gltf.accessors`` and return its index.

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        Target glTF object (modified in-place).
    buffer_view_index : int
        Index of the BufferView that backs this accessor.
    component_type : int
        glTF component type constant (e.g. ``pygltflib.FLOAT``).
    count : int
        Number of elements (not bytes).
    type_str : str
        glTF type string: ``"SCALAR"``, ``"VEC2"``, ``"VEC3"``, ``"VEC4"``,
        etc.
    normalized : bool, optional
        Whether integer values are normalised to ``[0, 1]`` or ``[-1, 1]``.

    Returns
    -------
    int
        Index of the new Accessor in ``gltf.accessors``.
    """
    acc = pygltflib.Accessor(
        bufferView=buffer_view_index,
        byteOffset=0,
        componentType=component_type,
        count=count,
        type=type_str,
        normalized=normalized,
    )
    gltf.accessors.append(acc)
    return len(gltf.accessors) - 1


# ---------------------------------------------------------------------------
# Feature-ID attribute
# ---------------------------------------------------------------------------

def _feature_id_dtype(n_features: int) -> tuple[np.dtype, int]:
    """Return the dtype/componentType for ``_FEATURE_ID_n`` vertex attributes.

    glTF requires vertex attribute buffer views to have a byteStride that is a
    multiple of 4.  Tightly-packed UNSIGNED_BYTE and UNSIGNED_SHORT have strides
    of 1 and 2 respectively, both of which violate this constraint.  FLOAT
    (stride 4) satisfies the requirement and is explicitly permitted by the
    EXT_mesh_features spec.
    """
    return np.dtype(np.float32), pygltflib.FLOAT


def _add_feature_id_accessor(
    gltf: pygltflib.GLTF2,
    feature_ids: npt.NDArray[np.uint32],
    n_features: int,
) -> int:
    """Write the per-vertex feature-ID array to the GLB blob and return its accessor index.

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        Target glTF object (modified in-place).
    feature_ids : numpy.ndarray
        Shape ``(n_vertices,)``, dtype ``uint32``.  Each entry is the index of
        the feature (mesh) that owns the corresponding vertex.
    n_features : int
        Total number of features; controls the narrowest integer type chosen.

    Returns
    -------
    int
        Accessor index.  This is assigned to the ``_FEATURE_ID_0`` primitive
        attribute.
    """
    dtype, comp_type = _feature_id_dtype(n_features)
    arr = feature_ids.astype(dtype)
    bv_idx = _append_buffer_view(gltf, arr.tobytes(), target=pygltflib.ARRAY_BUFFER)
    return _append_accessor(gltf, bv_idx, comp_type, len(arr), pygltflib.SCALAR)


# ---------------------------------------------------------------------------
# Property table column writers
# ---------------------------------------------------------------------------

_COMPONENT_TO_NUMPY: dict[str, type] = {
    "INT8": np.int8, "UINT8": np.uint8,
    "INT16": np.int16, "UINT16": np.uint16,
    "INT32": np.int32, "UINT32": np.uint32,
    "INT64": np.int64, "UINT64": np.uint64,
    "FLOAT32": np.float32, "FLOAT64": np.float64,
}

_SEMANTIC_TO_COMPONENTS: dict[str, int] = {
    "SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
}


def _write_numeric_column(gltf: pygltflib.GLTF2, col: ColumnInfo) -> dict:
    """Write a numeric scalar or vector property column to the GLB blob.

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        Target glTF object (modified in-place).
    col : ColumnInfo
        A column with ``kind`` ``"numeric_scalar"`` or ``"numeric_vec"``.

    Returns
    -------
    dict
        ``EXT_structural_metadata`` property-table column descriptor with a
        ``"values"`` key pointing to the buffer view index.
    """
    if col.component_type is None:
        raise ValueError(f"Numeric column {col.name!r} has no component type.")
    np_dtype = _COMPONENT_TO_NUMPY[col.component_type]
    arr: npt.NDArray = np.asarray(col.data, dtype=np_dtype)
    bv_idx = _append_buffer_view(gltf, arr.tobytes())
    return {"values": bv_idx}


def _write_string_column(gltf: pygltflib.GLTF2, values: list[str]) -> dict:
    """Write a STRING property column to the GLB blob.

    String columns require two buffer views: a UTF-8 data blob and a
    ``uint32`` offsets array (one entry per string plus one sentinel).

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        Target glTF object (modified in-place).
    values : list of str
        String values for the column (length = number of features).

    Returns
    -------
    dict
        Column descriptor with ``"values"`` (data buffer view) and
        ``"stringOffsets"`` (offsets buffer view) keys.
    """
    encoded = [s.encode("utf-8") for s in values]
    offsets = np.zeros(len(encoded) + 1, dtype=np.uint32)
    for i, b in enumerate(encoded):
        offsets[i + 1] = offsets[i] + len(b)

    off_bv = _append_buffer_view(gltf, offsets.tobytes())
    data_bv = _append_buffer_view(gltf, b"".join(encoded))
    return {"values": data_bv, "stringOffsets": off_bv}


def _write_boolean_column(
    gltf: pygltflib.GLTF2,
    values: list[bool] | npt.NDArray,
) -> dict:
    """Write a BOOLEAN property column to the GLB blob (packed bits).

    Boolean values are stored as a packed bit array per the
    ``EXT_structural_metadata`` specification: bit *i* of byte ``i // 8``
    stores feature *i*, least-significant-bit first.

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        Target glTF object (modified in-place).
    values : list of bool or numpy.ndarray
        Boolean values, length = number of features.

    Returns
    -------
    dict
        Column descriptor with a ``"values"`` key.
    """
    bools = list(values) if not isinstance(values, list) else values
    n_bytes = (len(bools) + 7) // 8
    arr = bytearray(n_bytes)
    for i, v in enumerate(bools):
        if v:
            arr[i // 8] |= 1 << (i % 8)
    bv_idx = _append_buffer_view(gltf, bytes(arr))
    return {"values": bv_idx}


# ---------------------------------------------------------------------------
# Schema builder
# ---------------------------------------------------------------------------

def _build_schema(columns: list[ColumnInfo], class_name: str) -> dict:
    """Build the ``EXT_structural_metadata`` schema JSON object.

    Parameters
    ----------
    columns : list of ColumnInfo
        All attribute columns.  Columns with ``kind == "json"`` are silently
        skipped (they are not representable in structural metadata).
    class_name : str
        Class name used as the key inside ``schema.classes``.

    Returns
    -------
    dict
        A dict conforming to the ``EXT_structural_metadata`` schema definition.
    """
    properties: dict[str, dict] = {}
    for col in columns:
        if col.kind == "json":
            continue
        prop: dict[str, Any] = {}
        if col.kind == "string":
            prop["type"] = "STRING"
        elif col.kind == "boolean":
            prop["type"] = "BOOLEAN"
        elif col.kind in ("numeric_scalar", "numeric_vec"):
            prop["type"] = col.semantic_type
            prop["componentType"] = col.component_type
            if col.no_data is not None:
                prop["noData"] = col.no_data
        properties[col.name] = prop

    return {
        "id": "schema_0",
        "classes": {class_name: {"properties": properties}},
    }


# ---------------------------------------------------------------------------
# Main injection function
# ---------------------------------------------------------------------------

def inject_metadata(
    gltf: pygltflib.GLTF2,
    feature_ids: npt.NDArray[np.uint32],
    columns: list[ColumnInfo],
    n_features: int,
    class_name: str = "Feature",
) -> pygltflib.GLTF2:
    """Add ``EXT_mesh_features`` and ``EXT_structural_metadata`` to a glTF object.

    Modifies ``gltf`` in-place and returns it.

    The function performs the following steps:

    1. Writes the per-vertex feature-ID array as a new accessor
       (``_FEATURE_ID_0``).
    2. Writes one property-table column per attribute (numeric → packed binary;
       strings → UTF-8 + uint32 offsets; booleans → packed bits).
    3. Builds the ``EXT_structural_metadata`` schema and property table.
    4. Attaches ``EXT_mesh_features`` to every primitive in every mesh.
    5. Registers both extension names in ``extensionsUsed``.

    Parameters
    ----------
    gltf : pygltflib.GLTF2
        The glTF object that already contains mesh primitives.  Modified
        in-place.
    feature_ids : numpy.ndarray
        Shape ``(n_vertices,)``, dtype ``uint32``.  Per-vertex feature index
        mapping each vertex to a feature (mesh).
    columns : list of ColumnInfo
        Attribute columns classified by
        :func:`~threedtiles_writer.attributes.validate_and_classify`.  Columns
        with ``kind == "json"`` are skipped.
    n_features : int
        Total number of features for this tile (= ``len(meshes)``).
    class_name : str, optional
        Name of the metadata class inside the schema.  Defaults to
        ``"Feature"``.

    Returns
    -------
    pygltflib.GLTF2
        The same object passed as ``gltf``, with extensions injected.

    Notes
    -----
    Both extensions are listed in ``extensionsUsed`` but **not** in
    ``extensionsRequired``.  Renderers that do not support the extensions will
    still display the geometry.

    Examples
    --------
    >>> from threedtiles_writer.metadata_gltf import inject_metadata
    >>> gltf = gltf_from_meshes([my_mesh])
    >>> gltf = inject_metadata(gltf, feature_ids, columns, n_features=2)
    """
    fid_accessor_idx = _add_feature_id_accessor(gltf, feature_ids, n_features)

    supported_columns = [c for c in columns if c.kind != "json"]

    pt_columns: dict[str, dict] = {}
    for col in supported_columns:
        if col.kind in ("numeric_scalar", "numeric_vec"):
            pt_columns[col.name] = _write_numeric_column(gltf, col)
        elif col.kind == "string":
            pt_columns[col.name] = _write_string_column(gltf, list(col.data))
        elif col.kind == "boolean":
            pt_columns[col.name] = _write_boolean_column(gltf, col.data)

    schema = _build_schema(columns, class_name)

    property_table: dict = {
        "class": class_name,
        "count": n_features,
        "properties": pt_columns,
    }

    if gltf.extensions is None:
        gltf.extensions = {}
    gltf.extensions["EXT_structural_metadata"] = {
        "schema": schema,
        "propertyTables": [property_table],
    }

    feature_id_def: dict = {"featureCount": n_features, "attribute": 0}
    if supported_columns:
        feature_id_def["propertyTable"] = 0

    ext_mesh_features = {"featureIds": [feature_id_def]}

    for mesh in gltf.meshes:
        for primitive in mesh.primitives:
            if primitive.attributes is None:
                primitive.attributes = pygltflib.Attributes()
            setattr(primitive.attributes, "_FEATURE_ID_0", fid_accessor_idx)

            if primitive.extensions is None:
                primitive.extensions = {}
            primitive.extensions["EXT_mesh_features"] = ext_mesh_features

    used = list(gltf.extensionsUsed or [])
    for ext in ("EXT_mesh_features", "EXT_structural_metadata"):
        if ext not in used:
            used.append(ext)
    gltf.extensionsUsed = used

    return gltf
