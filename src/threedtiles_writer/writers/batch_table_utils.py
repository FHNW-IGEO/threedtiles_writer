"""Shared Batch Table construction for 3D Tiles 1.0 content (B3DM and PNTS).

Both B3DM (mesh) and PNTS (point cloud) tiles carry per-feature metadata in a
py3dtiles :class:`~py3dtiles.tileset.content.batch_table.BatchTable`.  This
module holds the single classifier-driven builder both writers use, so the
numeric-binary vs. JSON storage decision lives in one place.
"""

from __future__ import annotations

from typing import Literal, cast

import numpy as np

from py3dtiles.tileset.content.batch_table import BatchTable

from ..attributes import ColumnInfo


def build_batch_table(columns: list[ColumnInfo]) -> BatchTable | None:
    """Construct a py3dtiles :class:`BatchTable` from a tile's (node-local) columns.

    Numeric scalar / vector columns are stored as binary; every other kind
    (string, boolean, json) is stored in the Batch Table JSON header.

    Parameters
    ----------
    columns : list of ColumnInfo
        Attribute columns already sliced to this tile's features (length of
        every column == number of features in the tile).

    Returns
    -------
    BatchTable or None
        ``None`` if ``columns`` is empty.
    """
    if not columns:
        return None
    bt = BatchTable()
    for col in columns:
        data = col.data

        if col.kind in ("numeric_scalar", "numeric_vec"):
            arr = np.asarray(data)
            prop_type = cast(
                Literal["SCALAR", "VEC2", "VEC3", "VEC4"],
                col.semantic_type or "SCALAR",
            )
            bt.add_property_as_binary(col.name, arr, prop_type)
        else:
            bt.add_property_as_json(
                col.name, list(data) if isinstance(data, np.ndarray) else data
            )
    return bt
