# Implementation Plan: `threedtiles_writer` — a Python package for writing 3D Tiles 1.0 and 1.1

## 1. Goal

A Python package exposing two top-level functions:

- `write_tileset_v1_0(meshes, attributes, output_dir, ...)` — produces a 3D Tiles **1.0** tileset (OGC 18-053r2): `tileset.json` + B3DM tile content with a Batch Table for per-feature metadata.
- `write_tileset_v1_1(meshes, attributes, output_dir, ...)` — produces a 3D Tiles **1.1** tileset (OGC 22-025r4): `tileset.json` + GLB tile content with `EXT_mesh_features` + `EXT_structural_metadata` for per-feature metadata.

Both take a single mesh or a list of meshes plus metadata (attribute tables) and write a complete, valid tileset to disk.

Built on **py3dtiles v12.1.1** (Apache-2.0), which already provides tileset serialization for both spec versions, B3DM/Batch Table writing, and GLB tile content.

---

## 2. What py3dtiles v12.1.1 gives us (verified against source)

| Capability | API | Status |
|---|---|---|
| Tileset for either spec version | `TileSet(geometric_error, spec_version=SpecVersion.V1_0 \| V1_1)` → `asset.version` set accordingly | ✅ |
| Write tileset + tile content to disk | `TileSet.write_to_directory(path, overwrite)`, `TileSet.write_as_json(path)` | ✅ |
| Tile hierarchy | `Tile` with `bounding_volume`, `geometric_error`, `refine`, `transform`, `content`, `children` | ✅ |
| Bounding volumes | `BoundingVolumeBox` / `Sphere` / `Region`, with `set_from_points()` | ✅ |
| 1.0 content: B3DM from arrays | `B3dm.from_numpy_arrays(points, triangles, batch_table, feature_table, normal, uvs, batchids, transform, texture_uri, material)` | ✅ |
| 1.0 content: B3DM from glTF | `B3dm.from_gltf(gltf, batch_table, feature_table)` | ✅ |
| 1.0 metadata: Batch Table | `BatchTable.add_property_as_json(name, list)` and `add_property_as_binary(name, ndarray, property_type)` | ✅ |
| 1.1 content: GLB tile content | `Gltf.from_meshes(meshes, transform)` (added in v12.1.0, "gltf as tile content, following the 1.1 version of the spec") | ✅ |
| High-level glTF construction | `GltfMesh(points, name, normals, primitives, batchids, uvs, additional_attributes, properties)`, `GltfPrimitive(triangles, material, texture_uri, mode)`, `gltf_from_meshes(...) -> pygltflib.GLTF2` | ✅ |

### Gaps our package must fill

1. **1.1 per-feature metadata.** py3dtiles has no support for `EXT_mesh_features` / `EXT_structural_metadata`. We must inject these extensions into the `pygltflib.GLTF2` object ourselves (write `_FEATURE_ID_0` vertex attribute, property-table buffer views, embedded schema, `extensionsUsed`).
2. **Mesh ingestion.** py3dtiles takes raw numpy arrays; we need a friendly input model (dataclass and/or `trimesh.Trimesh` adapter).
3. **Feature/batch ID assignment** across a list of meshes (one feature per input mesh).
4. **Georeferencing helpers** (ECEF placement, y-up/z-up handling — see §3).
5. **Tiling strategy** when many meshes are passed (single tile vs. simple subdivision).

---

## 3. Spec requirements that drive the design

### Common to both versions (OGC 18-053r2 §"Coordinate reference system", 22-025r4 idem)

- Tileset CRS is right-handed **z-up**; geodetic tilesets use **ECEF (EPSG:4978)**, meters.
- `tile.transform` is a **column-major 4×4** matrix; used to place local-coordinate content on the globe.
- Every tile needs a `boundingVolume` and `geometricError ≥ 0`; the **root tile must declare `refine`** (`ADD` or `REPLACE`); tileset declares its own top-level `geometricError`.
- glTF assets are **y-up**; the runtime applies the y-up→z-up rotation (x→x, y→z, z→−y) to glTF content. **Consequence:** if user meshes are z-up (typical GIS/CAD data), we must rotate vertices into y-up before writing glTF/GLB payloads, for *both* versions (1.0 embeds glTF inside B3DM; 1.1 uses glTF directly).

### 3D Tiles 1.0 specifics (OGC 18-053r2)

- `asset.version = "1.0"`; content formats: **b3dm / i3dm / pnts / cmpt** (we implement b3dm only).
- B3DM = 28-byte header + Feature Table (`BATCH_LENGTH`, optional `RTC_CENTER`) + Batch Table + binary glTF.
- Per-feature metadata lives in the **Batch Table**; vertices carry a `_BATCHID` glTF attribute selecting the feature; `BATCH_LENGTH` = number of features.
- Batch Table properties: JSON arrays (any JSON type, length = `BATCH_LENGTH`) or binary-body references (`byteOffset` + `componentType` + `type`) for numeric data.

### 3D Tiles 1.1 specifics (OGC 22-025r4)

- `asset.version = "1.1"`; **glTF (.glb/.gltf) is the primary content format**; b3dm/pnts/i3dm remain only for backward compatibility and are deprecated.
- Per-feature metadata uses the **3D Metadata Specification** carried by two glTF extensions:
  - **`EXT_mesh_features`**: feature IDs per vertex via `_FEATURE_ID_n` attribute accessors (declared in `primitive.extensions["EXT_mesh_features"].featureIds` with `featureCount`, `attribute`, `propertyTable`).
  - **`EXT_structural_metadata`**: a `schema` (classes + typed properties: SCALAR/STRING/BOOLEAN/VECN/MATN/ENUM, component types INT8…FLOAT64) and `propertyTables` whose column values live in glTF **buffer views** (STRING columns need an additional `stringOffsets` buffer view).
- Tileset-level metadata is possible (`tileset.schema`, `tileset.metadata`, per-tile/content metadata, `groups`) — **out of scope for v1**, noted as a future extension.
- `extensionsUsed` must list both extensions; they are not `extensionsRequired` (renderers may ignore metadata).
- 1.1 also adds implicit tiling and multiple contents per tile — **out of scope for v1**.
- `CESIUM_RTC` is deprecated in 1.1; use `tile.transform` (or a glTF root-node translation) for placement. We will use `tile.transform` in both versions and avoid RTC entirely (double-precision quantization risk is acceptable for v1; documented as a limitation).

---

## 4. Package layout

```
threedtiles_writer/
├── pyproject.toml              # deps: py3dtiles==12.1.*, numpy, pygltflib; extras: trimesh, pyproj
├── src/threedtiles_writer/
│   ├── __init__.py             # re-exports write_tileset_v1_0, write_tileset_v1_1, MeshData
│   ├── mesh.py                 # MeshData dataclass + adapters (numpy, trimesh)
│   ├── attributes.py           # attribute table validation + type inference
│   ├── transforms.py           # z-up→y-up rotation, ECEF transform helpers
│   ├── tiling.py               # mesh→tile grouping, bounding volume computation
│   ├── writer_v10.py           # B3DM + BatchTable path
│   ├── writer_v11.py           # GLB path
│   ├── metadata_gltf.py        # EXT_mesh_features + EXT_structural_metadata injection (pure pygltflib)
│   └── exceptions.py
└── tests/
    ├── test_mesh.py
    ├── test_attributes.py
    ├── test_writer_v10.py      # round-trip via py3dtiles readers
    ├── test_writer_v11.py      # GLB parsing + extension JSON assertions
    └── test_validation.py      # optional: npx 3d-tiles-validator, skipped if unavailable
```

---

## 5. Public API design

### 5.1 Input model

```python
@dataclass
class MeshData:
    vertices: np.ndarray            # (n, 3) float32/float64, local coordinates
    faces: np.ndarray               # (m, 3) integer triangle indices
    normals: np.ndarray | None = None      # (n, 3); computed if absent (optional flag)
    uvs: np.ndarray | None = None           # (n, 2)
    material: pygltflib.Material | None = None
    texture_uri: str | None = None
    name: str | None = None
```

`as_mesh_data(obj)` accepts `MeshData`, `trimesh.Trimesh` (extra), or a `(vertices, faces)` tuple. One input mesh = **one feature** (one batch/feature ID).

### 5.2 Attributes (metadata)

```python
attributes: Mapping[str, Sequence[Any] | np.ndarray] | None
```

Column-oriented: each key is a property name, each value has `len == len(meshes)`; row *i* describes mesh *i*. Type handling in `attributes.py`:

| Input column type | 1.0 Batch Table | 1.1 property table |
|---|---|---|
| numeric ndarray (int8…float64) | binary body (`add_property_as_binary`) | SCALAR column buffer view |
| str / mixed / nested JSON | JSON header (`add_property_as_json`) | STRING column (+ stringOffsets); nested JSON rejected with clear error |
| bool | JSON header | BOOLEAN bitstream |
| (n, 2/3/4) numeric ndarray | binary VEC2/3/4 | VEC2/3/4 column |

### 5.3 Writer functions

```python
def write_tileset_v1_0(
    meshes: MeshLike | Sequence[MeshLike],
    output_dir: Path | str,
    attributes: Mapping[str, Sequence[Any]] | None = None,
    *,
    transform: np.ndarray | None = None,   # 4x4 column-major, local→ECEF; identity if None
    up_axis: Literal["z", "y"] = "z",      # input convention; "z" triggers y-up conversion for glTF payloads
    geometric_error: float = 100.0,
    refine: Literal["REPLACE", "ADD"] = "REPLACE",
    max_features_per_tile: int | None = None,   # None = single tile
    overwrite: bool = False,
) -> py3dtiles.tileset.TileSet: ...

def write_tileset_v1_1(...same signature...) -> py3dtiles.tileset.TileSet: ...
```

Returning the `TileSet` lets callers inspect/extend before or after the write. A georeferencing helper is provided separately:

```python
def ecef_transform(lon_deg: float, lat_deg: float, height_m: float = 0.0) -> np.ndarray
    # 4x4 east-north-up frame at the given geodetic position (EPSG:4979 → EPSG:4978), via pyproj (extra) or closed-form WGS84 formulas
```

---

## 6. Data flow

### Shared pipeline (`tiling.py`)
1. Normalize input → `list[MeshData]`; validate attribute column lengths.
2. Optionally rotate vertices/normals z-up → y-up (`transforms.py`).
3. Group meshes into tiles (v1: one tile, or chunks of `max_features_per_tile` as flat root children).
4. Per tile: concatenate vertex/face arrays with index offsets, build per-vertex feature-ID array (`batchids`), compute `BoundingVolumeBox.set_from_points()` **from the z-up tileset-space points** (bounding volumes live in tileset CRS, not glTF space).
5. Build `TileSet(geometric_error, spec_version=...)`, set root `refine`, `tile.transform`, attach content, `write_to_directory(output_dir, overwrite)`.

### 1.0 path (`writer_v10.py`)
- Build `BatchTable`; for each attribute column call `add_property_as_binary` (numeric) or `add_property_as_json` (everything else).
- `B3dm.from_numpy_arrays(points, triangles, batch_table=bt, normal=..., uvs=..., batchids=..., material=..., texture_uri=...)` — py3dtiles writes `BATCH_LENGTH` and `_BATCHID` for us.
- Content URI: `tiles/{i}.b3dm`.

### 1.1 path (`writer_v11.py` + `metadata_gltf.py`)
- Build `GltfMesh(points, normals=..., uvs=..., primitives=[GltfPrimitive(triangles, material=...)])` per tile; `gltf_from_meshes(...)` → `pygltflib.GLTF2`.
- `metadata_gltf.py` then post-processes the GLTF2 object (this is the core new code):
  1. Append a `_FEATURE_ID_0` accessor (per-vertex uint16/uint32 feature IDs; **no normalization, 4-byte-aligned buffer views**) — via `GltfMesh.additional_attributes` if it round-trips cleanly, else manual accessor insertion (decide in the Phase-3 spike).
  2. Build `EXT_structural_metadata`: embedded `schema` (one class, properties typed per §5.2), `propertyTables[0]` with one buffer-view-backed column per attribute.
  3. Add `EXT_mesh_features` to each primitive: `featureIds: [{featureCount, attribute: 0, propertyTable: 0}]`.
  4. Register both in `extensionsUsed` (not `extensionsRequired`).
- Wrap with `Gltf(gltf=gltf2)`; content URI: `tiles/{i}.glb`.

---

## 7. Implementation phases

| Phase | Deliverable | Notes |
|---|---|---|
| **1. Scaffolding** | pyproject, package skeleton, CI lint/test, pinned `py3dtiles==12.1.*` | half day |
| **2. Mesh + attributes layer** | `mesh.py`, `attributes.py`, `transforms.py` with unit tests | pure numpy, no I/O |
| **3. Spike: py3dtiles behaviors** | Short test script answering: (a) does `B3dm.from_numpy_arrays` apply any axis conversion or write vertices verbatim? (b) what attribute name do `GltfMesh.batchids` produce (`_BATCHID` vs `_FEATURE_ID_0`)? (c) do `GltfMesh.additional_attributes` survive into the GLB unmodified? (d) accepted dtypes for `triangles` (docstring says uint8 — verify uint16/uint32 work) | **De-risks everything downstream; do before writers** |
| **4. 1.0 writer** | `writer_v10.py` end-to-end, round-trip test (read back with `read_binary_tile_content` + `TileSet.from_file`, assert geometry & batch-table values) | mostly glue over py3dtiles |
| **5. 1.1 metadata module** | `metadata_gltf.py` with exhaustive unit tests (parse written GLB with pygltflib, assert extension JSON + decoded buffer views) | the only genuinely new spec-level code; budget the most time here |
| **6. 1.1 writer** | `writer_v11.py` end-to-end | glue + Phase 5 |
| **7. Tiling & georeferencing** | `max_features_per_tile` chunking, `ecef_transform`, bounding-volume tests | |
| **8. Validation & docs** | CesiumJS/py3dtiles-viewer visual check; `3d-tiles-validator` (Node) run on both outputs in CI (skippable); README with examples | validator is the authoritative conformance check for both versions |

---

## 8. Key decisions & risks

1. **Metadata granularity = per mesh.** One feature ID per input mesh. Per-vertex or per-texel metadata (possible in 1.1) is out of scope; the column-oriented API leaves room to add it later.
2. **Up-axis handling is the #1 correctness risk.** Whether py3dtiles applies the y-up conversion itself is unverified — hence the Phase-3 spike. Getting this wrong produces tilesets that "work" but render rotated 90°. Acceptance test: a known mesh placed at a known lon/lat renders upright in CesiumJS in both versions.
3. **1.1 metadata is hand-rolled.** pygltflib has no typed support for `EXT_mesh_features`/`EXT_structural_metadata`; both ship as plain dicts in `extensions`. Mitigation: validate against the extension JSON schemas (vendored from the CesiumGS spec repos) in tests, plus `3d-tiles-validator`.
4. **No RTC / precision.** Vertices are float32 in glTF; with `tile.transform` carrying the ECEF offset, local coordinates stay small and precision is fine. Document that callers must pass *local* coordinates + `transform`, not raw ECEF vertices.
5. **Out of scope for v1** (documented): implicit tiling, multiple contents per tile, tileset-level metadata/groups, i3dm/pnts/cmpt, LOD hierarchies with real geometric-error cascades, draco/meshopt compression, texture atlasing.
6. **py3dtiles pin.** v12.1.x is recent (2026-03); pin minor version and add a CI job against the latest release to catch API drift.

---

## 9. Dependencies

- **Required:** `py3dtiles==12.1.*` (pulls `numpy`, `pygltflib`), Python ≥ 3.10 (py3dtiles requirement; enables `dataclass` + modern typing).
- **Extras:** `trimesh` (`[trimesh]` — mesh adapter), `pyproj` (`[geo]` — `ecef_transform`).
- **Dev/test:** `pytest`, Node + `3d-tiles-validator` (optional CI step).

## 10. References

- 3D Tiles 1.0 — OGC 18-053r2: https://docs.ogc.org/cs/18-053r2/18-053r2.html
- 3D Tiles 1.1 — OGC 22-025r4: https://docs.ogc.org/cs/22-025r4/22-025r4.html
- `EXT_mesh_features` / `EXT_structural_metadata` specs: https://github.com/CesiumGS/glTF (3d-tiles branch extensions)
- py3dtiles v12.1.1 docs: https://py3dtiles.org/v12.1.1/
- 3d-tiles-validator: https://github.com/CesiumGS/3d-tiles-validator
