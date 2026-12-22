Installation
============

Requirements
------------

* **Python** ≥ 3.12
* **py3dtiles** ≥ 12.1, < 13
* **numpy**
* **pygltflib**

All runtime dependencies are installed automatically with the package.

Install from GitHub
-------------------

The package is not published on PyPI; install it directly from GitHub:

.. code-block:: bash

   pip install "git+https://github.com/FHNW-IGEO/threedtiles_writer.git"

Install from source
-------------------

For development, clone the repository and install it in editable mode:

.. code-block:: bash

   git clone https://github.com/FHNW-IGEO/threedtiles_writer.git
   cd threedtiles_writer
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

   # from a source checkout
   pip install -e ".[dev]"        # tests + all extras
   pip install -e ".[trimesh]"    # a single extra

   # directly from GitHub
   pip install "threedtiles-writer[trimesh] @ git+https://github.com/FHNW-IGEO/threedtiles_writer.git"

Verifying
---------

.. code-block:: bash

   python -m pytest
