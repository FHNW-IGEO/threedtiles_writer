"""Compose several existing tilesets under one root via external-tileset references.

A 3D Tiles tile may reference another ``tileset.json`` as its content (an
"external tileset").  :func:`write_external_index` writes a thin root
``tileset.json`` whose children point at existing sub-tilesets, giving them a
single entry point.

This is useful on its own for combining regional tilesets, and it is the
building block a future **incremental-update** feature will reuse: appending new
data becomes "write a new sub-tileset and add one more external child here".
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Sequence

from py3dtiles.tileset import Tile, TileSet
from py3dtiles.tileset.tileset import SpecVersion

from .tiling import to_spec_version


def write_external_index(
    children: Sequence[Path | str],
    output_dir: Path | str,
    *,
    geometric_error: float | None = None,
    transform=None,
    overwrite: bool = False,
) -> TileSet:
    """Write a root ``tileset.json`` that references existing sub-tilesets.

    Each child is attached as a tile whose ``content.uri`` points at the child's
    ``tileset.json``.  The child's root bounding volume and geometric error are
    read from its file, and the root index's bounding volume is the union of all
    children.

    Parameters
    ----------
    children : sequence of str or Path
        Paths to existing ``tileset.json`` files to reference.
    output_dir : str or Path
        Directory to receive the index ``tileset.json``; created if missing.
        Child ``content.uri`` values are written relative to this directory.
    geometric_error : float, optional
        Geometric error for the index tileset.  Defaults to the maximum of the
        children's root geometric errors.
    transform : numpy.ndarray, optional
        4×4 column-major placement matrix applied to the index root tile.
    overwrite : bool, optional
        When ``True`` an existing index ``tileset.json`` is replaced; otherwise a
        pre-existing one raises :exc:`FileExistsError`.

    Returns
    -------
    py3dtiles.tileset.TileSet
        The index tileset (already written to disk).

    Raises
    ------
    ValueError
        If ``children`` is empty.
    FileExistsError
        If the index ``tileset.json`` exists and ``overwrite=False``.

    Examples
    --------
    >>> from threedtiles_writer import write_mesh_tiled, write_external_index
    >>> write_mesh_tiled(east_buildings, "out/east", version="1.1")
    >>> write_mesh_tiled(west_buildings, "out/west", version="1.1")
    >>> write_external_index(["out/east/tileset.json", "out/west/tileset.json"],
    ...                      "out", overwrite=True)
    """
    child_paths = [Path(c) for c in children]
    if not child_paths:
        raise ValueError("write_external_index requires at least one child tileset.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    version: SpecVersion = SpecVersion.V1_1
    child_errors: list[float] = []
    index_root = Tile(geometric_error=0.0, refine_mode="REPLACE")

    for path in child_paths:
        sub = TileSet.from_file(path)
        sub_version = sub.asset.version
        version = (
            sub_version
            if isinstance(sub_version, SpecVersion)
            else to_spec_version(str(sub_version))
        )
        child_ge = sub.root_tile.geometric_error
        child_errors.append(child_ge)

        rel = os.path.relpath(path, output_dir)
        child_tile = Tile(
            geometric_error=child_ge,
            refine_mode=sub.root_tile.get_refine_mode() or "REPLACE",
            content_uri=Path(rel),
        )
        # Bounding volume already expressed in the sub-tileset's parent frame.
        child_tile.bounding_volume = copy.deepcopy(
            sub.root_tile.get_transformed_bounding_volume()
        )
        index_root.add_child(child_tile)

    root_ge = geometric_error if geometric_error is not None else max(child_errors)
    if transform is not None:
        index_root.transform = transform

    ts = TileSet(geometric_error=root_ge, spec_version=version)
    ts.root_tile = index_root

    tileset_json = output_dir / "tileset.json"
    if tileset_json.exists():
        if overwrite:
            tileset_json.unlink()
        else:
            raise FileExistsError(
                f"Tileset already exists at {tileset_json}. Pass overwrite=True to replace it."
            )
    ts.write_as_json(tileset_json)
    return ts
