Building the documentation
==========================

This documentation is built with `Sphinx <https://www.sphinx-doc.org/>`_ and
hosted on `Read the Docs <https://readthedocs.org/>`_. You only need to build it
locally if you are editing the docs or want an offline copy.

Prerequisites
-------------

Install the documentation toolchain. ``autodoc`` imports the package, so its
runtime dependencies must be importable too — installing the package (editable is
convenient during development) is the simplest way:

.. code-block:: bash

   pip install -e .
   pip install -r docs/requirements.txt

``docs/requirements.txt`` pulls in Sphinx, the Read the Docs theme, MyST
(Markdown support), and the ``py3dtiles`` / ``pygltflib`` / ``numpy`` runtime
dependencies.

Building the HTML
-----------------

Use the bundled ``Makefile`` (Linux/macOS):

.. code-block:: bash

   cd docs
   make html

or ``make.bat`` (Windows):

.. code-block:: bat

   cd docs
   make.bat html

Or call ``sphinx-build`` directly from the repository root, which works
identically on every platform:

.. code-block:: bash

   sphinx-build -b html docs docs/_build/html

The generated site is written to ``docs/_build/html``; open
``docs/_build/html/index.html`` in a browser.

Checking for problems
---------------------

To treat warnings as errors (useful before pushing, and what keeps the API
reference honest), add ``-W``:

.. code-block:: bash

   sphinx-build -b html -W --keep-going docs docs/_build/html
