"""threedtiles_writer — write 3D Tiles 1.0 and 1.1 tilesets from meshes and metadata."""
__version__ = "0.1.0"

from .exceptions import (
    InvalidAttributesError,
    InvalidMeshError,
    InvalidPointCloudError,
    Tiles3dWriterError,
    UnsupportedAttributeTypeError,
    UnsupportedVersionError,
)
from .mesh import MeshData, as_mesh_data, normalize_mesh_input
from .pointcloud import (
    PointCloudData,
    as_pointcloud_data,
    normalize_pointcloud_input,
)
from .content import MeshContent, PointCloudContent, TileContent
from .tiling import (
    BoundingVolumeFn,
    compute_bounding_box,
    compute_oriented_bounding_box,
)
from .transforms import ecef_transform, geographic_to_geocentric, identity_transform
from .tree import (
    TileNode,
    apply_tile_transforms,
    apply_to_tiles,
    bake_transform,
    iter_tile_nodes,
    write_tileset_tree,
)
from .tiling_mesh import build_mesh_tree, write_mesh_tiled
from .tiling_pointcloud import build_pointcloud_octree, write_pointcloud_tiled
from .external_index import write_external_index
from .writers.writer_pnts import write_pointcloud_v1_0
from .writers.writer_points_glb import write_pointcloud_v1_1
from .writers.writer_v10 import write_tileset_v1_0
from .writers.writer_v11 import write_tileset_v1_1

__all__ = [
    "MeshData",
    "as_mesh_data",
    "normalize_mesh_input",
    "PointCloudData",
    "as_pointcloud_data",
    "normalize_pointcloud_input",
    "write_tileset_v1_0",
    "write_tileset_v1_1",
    "write_pointcloud_v1_0",
    "write_pointcloud_v1_1",
    "build_pointcloud_octree",
    "write_pointcloud_tiled",
    "build_mesh_tree",
    "write_mesh_tiled",
    "write_external_index",
    "compute_bounding_box",
    "compute_oriented_bounding_box",
    "BoundingVolumeFn",
    "TileNode",
    "TileContent",
    "MeshContent",
    "PointCloudContent",
    "write_tileset_tree",
    "iter_tile_nodes",
    "apply_to_tiles",
    "apply_tile_transforms",
    "bake_transform",
    "ecef_transform",
    "geographic_to_geocentric",
    "identity_transform",
    "Tiles3dWriterError",
    "InvalidMeshError",
    "InvalidPointCloudError",
    "InvalidAttributesError",
    "UnsupportedAttributeTypeError",
    "UnsupportedVersionError",
]
