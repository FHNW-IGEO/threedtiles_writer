Installation
============

Requirements
------------

* **Python** ≥ 3.10
* **py3dtiles** == 12.1.*
* **numpy**
* **pygltflib**

All runtime dependencies are installed automatically with the package.

Install from source
-------------------

.. code-block:: bash

   git clone <repo-url>
   cd threedtiles-writer
   pip install -e .

Optional extras
---------------

Some input adapters and ingestion helpers require extra dependencies:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Extra
     - Installs
     - Enables
   * - ``trimesh``
     - ``trimesh``
     - ``trimesh.Trimesh`` / ``trimesh.PointCloud`` input adapters
   * - ``geo``
     - ``pyproj``
     - alternative ``ecef_transform`` backend
   * - ``las``
     - ``laspy``
     - LAS / LAZ point-cloud ingestion
   * - ``ply``
     - ``plyfile``
     - PLY point-cloud ingestion
   * - ``dev``
     - ``pytest`` + all extras
     - running the test suite

.. code-block:: bash

   pip install -e ".[dev]"        # tests + all extras
   pip install -e ".[trimesh]"    # a single extra

Verifying
---------

.. code-block:: bash

   python -m pytest
