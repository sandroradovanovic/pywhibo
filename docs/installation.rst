Installation
============

pywhibo needs Python 3.10 or newer, NumPy, SciPy and scikit-learn.

.. code-block:: bash

   pip install pywhibo              # once released on PyPI
   pip install -e .                 # from a source checkout
   pip install -e ".[fast]"         # optional: numba-compiled tree and clustering kernels
   pip install -e ".[plot]"         # optional: matplotlib for pywhibo.plot
   pip install -e ".[test]"         # pytest, pandas and matplotlib for the test suite
   pip install -e ".[docs]"         # Sphinx and extensions to build this documentation

With `numba <https://numba.pydata.org>`_ installed, the numerical split search
of the decision tree and the ``"online"`` and ``"medoid"`` updates of clustering
run in compiled, multi-threaded kernels (``engine="auto"``). Both engines give
identical results; the first fit compiles the kernels once (a few seconds) and
caches them on disk.

Building the documentation
--------------------------

.. code-block:: bash

   pip install -e ".[docs]"
   python -m sphinx -b html docs docs/_build/html

Set the environment variable ``PYWHIBO_DOCS_SKIP_GALLERY=1`` to skip running the
examples for a faster build.
