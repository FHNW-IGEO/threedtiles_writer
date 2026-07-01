"""Custom exceptions for threedtiles_writer."""


class Tiles3dWriterError(Exception):
    """Base class for all threedtiles_writer errors.

    Catch this to handle any error raised by the package.
    """


class InvalidMeshError(Tiles3dWriterError):
    """Raised when a mesh has invalid geometry.

    Common causes include wrong array shapes (vertices not (n, 3), faces not
    (m, 3)) or mismatched normal / UV array lengths.
    """


class InvalidPointCloudError(Tiles3dWriterError):
    """Raised when a point cloud has invalid geometry.

    Common causes include wrong array shapes (positions not (n, 3), colors not
    (n, 3) or (n, 4)) or mismatched normal / attribute array lengths.
    """


class InvalidAttributesError(Tiles3dWriterError):
    """Raised when attribute columns have the wrong length or unsupported types.

    Every column in the ``attributes`` dict must have exactly ``len(meshes)``
    rows — one entry per feature.
    """


class UnsupportedAttributeTypeError(Tiles3dWriterError):
    """Raised when an attribute value type cannot be mapped to 3D Tiles metadata.

    Currently triggered by numeric arrays with more than 4 columns (VEC4 is the
    maximum supported vector width).
    """


class UnsupportedVersionError(Tiles3dWriterError):
    """Raised when an unsupported 3D Tiles spec version string is requested.

    Only ``"1.0"`` (B3DM + Batch Table) and ``"1.1"`` (GLB + structural
    metadata) are supported.  Any other value raises this error rather than
    silently falling back to a default version.
    """
