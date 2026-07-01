3D Gaussian splatting
=====================

.. note::

   3D Gaussian splatting is **not** written by this package. It is produced by an
   external, purpose-built tool. This page documents the recommended workflow and
   why splats are handled out of process.

Why an external tool?
---------------------

The mesh and point-cloud writers in this package target stable, ratified 3D
Tiles content types. The 3D Tiles gaussian-splat representation — the
``KHR_gaussian_splatting`` glTF extension plus SPZ compression — is still an
evolving, Cesium-driven convention, and a mature converter already targets it.
Reimplementing that against a moving specification would duplicate work and carry
interop risk, so splats are delegated by design.

Recommended tool
----------------

`3dgs-ply-3dtiles-converter
<https://github.com/WilliamLiu-1997/3DGS-PLY-3DTiles-Converter>`_ (Node.js,
Apache-2.0) converts 3D Gaussian Splatting ``.ply`` files to 3D Tiles:

* uses ``KHR_gaussian_splatting`` + ``KHR_gaussian_splatting_compression_spz_2``,
* declares top-level ``3DTILES_content_gltf`` so **CesiumJS** detects the splat
  content,
* builds adaptive k-d-tree LOD with splat simplification, and
* supports georeferencing.

.. code-block:: bash

   npm install -g 3dgs-ply-3dtiles-converter

   # Basic conversion
   3dgs-ply-3dtiles-converter scene.ply output_tiles

   # Georeferenced placement — conceptually the same as
   # ecef_transform(lon, lat, height):
   3dgs-ply-3dtiles-converter --coordinate "[47.37,8.55,400]" scene.ply output_tiles

Interoperation
--------------

The resulting ``tileset.json`` can be served alongside tilesets produced by this
package — for example combined under a single entry point with
:func:`~threedtiles_writer.write_external_index` — and viewed in the same CesiumJS
scene.
