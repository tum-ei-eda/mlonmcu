.. highlight:: shell

============
Installation
============


Stable release
--------------

To install ML on MCU, run this command in your terminal:

.. code-block:: console

    $ pip install mlonmcu

This is the preferred method to install ML on MCU, as it will always install the most recent stable release.

If you don't have `pip`_ installed, this `Python installation guide`_ can guide
you through the process.

.. _pip: https://pip.pypa.io
.. _Python installation guide: http://docs.python-guide.org/en/latest/starting/installation/


From sources
------------

The sources for ML on MCU can be downloaded from the `Github repo`_.

You can either clone the public repository:

.. code-block:: console

    $ git clone git://github.com/tum-ei-eda/mlonmcu

Or download the `tarball`_:

.. code-block:: console

    $ curl -OJL https://github.com/tum-ei-eda/mlonmcu/tarball/master

Once you have a copy of the source, you can install it with:

.. code-block:: console

    $ python setup.py install


.. _Github repo: https://github.com/tum-ei-eda/mlonmcu
.. _tarball: https://github.com/tum-ei-eda/mlonmcu/tarball/master

Workspace Python requirements
-----------------------------

After creating a workspace with ``mlonmcu init --venv``, use its launcher to
generate and install the Python packages selected by its configuration.

.. code-block:: console

    $ ./workspace/mlonmcu setup --install-requirements

Run the command again after changing the workspace's features or Python
requirements. Use ``setup -g`` to generate the file for inspection. When the
workspace venv is unavailable, activate a custom venv and confirm the displayed
interpreter, or use ``setup --install-requirements --force`` for unattended use.
