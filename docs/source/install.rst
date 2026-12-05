Installation
============

The preferred way to install this package is by using the `Python package index`_::

    pip install aihwkit

Similarly this package can also be installed using ``Conda`` package for AIHWKIT
available in Conda-forge,

* CPU ::

    conda install -c conda-forge aihwkit

* GPU ::

    conda install -c conda-forge aihwkit-gpu

Similarly for GPU support, you can also build a ``docker`` container following the `CUDA Dockerfile instructions`_.
You can then run a GPU enabled docker container using the following command from your project directory ::

    docker run --rm -it --gpus all -v $(pwd):$HOME --name aihwkit aihwkit:cuda bash

.. note::
    Please refer to the :doc:`advanced_install` page for instruction on how to
    compile the library for your environment in case you encounter errors during
    installing from pip.

The package require the following runtime libraries to be installed in your
system:

* `OpenBLAS`_: 0.3.3+
* `CUDA Toolkit`_: 9.0+ (only required for the GPU-enabled simulator [#f1]_)

.. note::
    Please note that the current pip wheels are only compatible with ``PyTorch``
    ``1.6.0``. If you need to use a different ``PyTorch`` version, please
    refer to the :doc:`advanced_install` section in order to compile a custom
    version. More details about the ``PyTorch`` compatibility can be found in
    this `issue`_.

AMD GPUs (ROCm)
---------------

Wheels of aihwkit 1.2.0 for ROCm 10.2 are published on the
`AMD-Ecosystem/aihwkit releases`_ page for Linux and Windows (x86-64) and
Python 3.11 to 3.14. Each wheel contains GPU code for every AMD GPU that ROCm
10.2 supports, takes the ROCm libraries from the ROCm Python packages, and
requires exactly the PyTorch build it was compiled against,
``torch==2.15.0+rocm10.2.0``. Install that PyTorch for your GPU first, then the
wheel for your Python version and platform (here Python 3.12 on Linux; on
Windows use the ``win_amd64`` wheel)::

    pip install "torch[device-gfx90a]==2.15.0+rocm10.2.0" "torchvision==0.29.2+rocm10.2.0" \
        --index-url https://stable.repo.amd.com/rocm/whl-next/ --extra-index-url https://pypi.org/simple
    pip install https://github.com/AMD-Ecosystem/aihwkit/releases/download/v1.2.0+rocm10.2.0/aihwkit-1.2.0+rocm10.2.0-cp312-cp312-manylinux_2_28_x86_64.whl \
        --extra-index-url https://stable.repo.amd.com/rocm/whl-next/

Replace ``gfx90a`` with the ``gfx`` target of your GPU. The
``device-gfx<target>`` extra installs PyTorch's own GPU code for that target;
without it PyTorch imports, but every GPU operation fails with
``hipErrorInvalidKernelFile``. Install the wheel by its URL: a plain
``pip install aihwkit`` resolves to the CPU package on PyPI.

Optional features
-----------------

The package contains optional functionality that is not installed as part of
the default installed. In order to install the extra dependencies, the
recommended way is by specifying the extra ``visualization`` dependencies::

    pip install aihwkit[visualization]

Verifying the installation
--------------------------

If the library was installed correctly, you can use the following snippet for
creating an analog layer and predicting the output::

    from torch import Tensor
    from aihwkit.nn import AnalogLinear

    model = AnalogLinear(2, 2)
    model(Tensor([[0.1, 0.2], [0.3, 0.4]]))

If you encounter any issues during the installation or executing the snippet,
please refer to the :doc:`advanced_install` section for more details and don't
hesitate on using the `issue tracker`_ for additional support.

Next Steps
----------

You can read more about the PyTorch layers in the :doc:`using_pytorch`
section, and about the internal analog tiles in the :doc:`using_simulator`
section.

.. [#f1] Note that GPU support is not available in OSX, as it depends on a
   platform that has official CUDA support.

.. _OpenBLAS: https://www.openblas.net
.. _CUDA Toolkit: https://developer.nvidia.com/accelerated-computing-toolkit
.. _issue tracker: https://github.com/IBM/aihwkit/issues
.. _issue: https://github.com/IBM/aihwkit/issues/52
.. _Python package index: https://pypi.org/project/aihwkit/
.. _AMD-Ecosystem/aihwkit releases: https://github.com/AMD-Ecosystem/aihwkit/releases
.. _CUDA Dockerfile instructions: https://github.com/IBM/aihwkit/blob/master/docs/source/advanced_install.rst#cuda-enabled-docker-image
