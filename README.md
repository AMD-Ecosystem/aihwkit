# IBM Analog Hardware Acceleration Kit

![PyPI](https://img.shields.io/pypi/v/aihwkit)
[![test-and-lint](https://github.com/IBM/aihwkit/actions/workflows/test-and-lint.yml/badge.svg?branch=master)](https://github.com/IBM/aihwkit/actions/workflows/test-and-lint.yml)
[![Documentation Status](https://readthedocs.org/projects/aihwkit/badge/?version=latest)](https://aihwkit.readthedocs.io/en/latest/?badge=latest)
![PyPI - License](https://img.shields.io/pypi/l/aihwkit)
[![arXiv](https://img.shields.io/badge/arXiv-2104.02184-green.svg)](https://arxiv.org/abs/2104.02184)

## Looking for fast hardware-aware training?

Try [**AIHWKit-Lightning**](https://github.com/IBM/aihwkit-lightning): a fast
and scalable toolkit for hardware-aware training of large neural networks on
Analog In-Memory Computing (AIMC) hardware. It is the go-to option when
training speed and scale are what you need.

## Description

_IBM Analog Hardware Acceleration Kit_ is an open source Python toolkit for
exploring and using the capabilities of in-memory computing devices in the
context of artificial intelligence.

> :warning: This library is currently in beta and under active development.
> Please be mindful of potential issues and keep an eye for improvements,
> new features and bug fixes in upcoming versions.

The toolkit consists of two main components:

### Pytorch integration

A series of primitives and features that allow using the toolkit within
[`PyTorch`]:

* Analog neural network modules (fully connected layer, 1d/2d/3d convolution
  layers, LSTM layer, sequential container).
* Analog training using torch training workflow:
  * Analog torch optimizers (SGD).
  * Analog in-situ training using customizable device models and algorithms
    (Tiki-Taka).
* Analog inference using torch inference workflow:
  * State-of-the-art statistical model of a phase-change memory (PCM) array
    calibrated on hardware measurements from a 1 million PCM devices chip.
  * Hardware-aware training with hardware non-idealities and noise
    included in the forward pass to make the trained models more
    robust during inference on Analog hardware.

### Analog devices simulator

A high-performant (CUDA- and ROCm/HIP-capable) C++ simulator that allows for
simulating a wide range of analog devices and crossbar configurations
by using abstract functional models of material characteristics with
adjustable parameters. Features include:

* Forward pass output-referred noise and device fluctuations, as well
  as adjustable ADC and DAC discretization and bounds
* Stochastic update pulse trains for rows and columns with finite
  weight update size per pulse coincidence
* Device-to-device systematic variations, cycle-to-cycle noise and
  adjustable asymmetry during analog update
* Adjustable device behavior for exploration of material specifications for
  training and inference
* State-of-the-art dynamic input scaling, bound management, and update
  management schemes

### Other features

Along with the two main components, the toolkit includes other
functionalities such as:

* A library of device presets that are calibrated to real hardware data and
  based on models in the literature, along with a configuration that specifies a particular device and optimizer choice.
* A module for executing high-level use cases ("experiments"), such as neural
  network training with minimal code overhead.
* A utility to automatically convert a downloaded model (e.g., pre-trained) to its equivalent Analog
  model by replacing all linear/conv layers to Analog layers (e.g., for convenient hardware-aware training).
* Integration with the [AIHW Composer] platform, a no-code web experience that allows executing
  experiments in the cloud.

## How to cite?

In case you are using the _IBM Analog Hardware Acceleration Kit_ for
your research, please cite the AICAS21 paper that describes the toolkit:

> Malte J. Rasch, Diego Moreda, Tayfun Gokmen, Manuel Le Gallo, Fabio Carta,
> Cindy Goldberg, Kaoutar El Maghraoui, Abu Sebastian, Vijay Narayanan.
> ["A flexible and fast PyTorch toolkit for simulating training and inference on
> analog crossbar arrays"](https://ieeexplore.ieee.org/abstract/document/9458494) (2021 IEEE 3rd International Conference on Artificial Intelligence Circuits and Systems)
>

## Usage

### Training example

```python
from torch import Tensor
from torch.nn.functional import mse_loss

# Import the aihwkit constructs.
from aihwkit.nn import AnalogLinear
from aihwkit.optim import AnalogSGD

x = Tensor([[0.1, 0.2, 0.4, 0.3], [0.2, 0.1, 0.1, 0.3]])
y = Tensor([[1.0, 0.5], [0.7, 0.3]])

# Define a network using a single Analog layer.
model = AnalogLinear(4, 2)

# Use the analog-aware stochastic gradient descent optimizer.
opt = AnalogSGD(model.parameters(), lr=0.1)
opt.regroup_param_groups(model)

# Train the network.
for epoch in range(10):
    pred = model(x)
    loss = mse_loss(pred, y)
    loss.backward()

    opt.step()
    print('Loss error: {:.16f}'.format(loss))
```

You can find more examples in the [`examples/`] folder of the project, and
more information about the library in the [documentation]. Please note that
the examples have some additional dependencies - you can install them via
`pip install -r requirements-examples.txt`.
You can find interactive notebooks and tutorials in the [`notebooks/`] directory.

### Further reading

We also recommend to take a look at the tutorial article that
describes the usage of the toolkit that can be found here:

> Manuel Le Gallo, Corey Lammie, Julian Buechel, Fabio Carta, Omobayode Fagbohungbe,
> Charles Mackin, Hsinyu Tsai, Vijay Narayanan, Abu Sebastian, Kaoutar El Maghraoui,
> Malte J. Rasch.
> ["Using the IBM Analog In-Memory Hardware Acceleration Kit for Neural Network Training and Inference"](https://doi.org/10.1063/5.0168089)
> (APL Machine Learning Journal:1(4) 2023)
>


## What is Analog AI?

In traditional hardware architecture, computation and memory are siloed in
different locations. Information is moved back and forth between computation
and memory units every time an operation is performed, creating a limitation
called the [von Neumann bottleneck].

Analog AI delivers radical performance improvements by combining compute and
memory in a single device, eliminating the von Neumann bottleneck. By leveraging
the physical properties of memory devices, computation happens at the same place
where the data is stored. Such in-memory computing hardware increases the speed
and energy efficiency needed for next-generation AI workloads.

## What is an in-memory computing chip?

An in-memory computing chip typically consists of multiple arrays of memory
devices that communicate with each other. Many types of memory devices such as
[phase-change memory] (PCM), [resistive random-access memory] (RRAM), and
[Flash memory] can be used for in-memory computing.

Memory devices have the ability to store synaptic weights in their analog
charge (Flash) or conductance (PCM, RRAM) state. When these devices are arranged
in a crossbar configuration, it allows to perform an analog matrix-vector
multiplication in a single time step, exploiting the advantages of analog
storage capability and [Kirchhoff’s circuits laws]. You can learn more about
it in our [online demo].

In deep learning, data propagation through multiple layers of a neural network
involves a sequence of matrix multiplications, as each layer can be represented
as a matrix of synaptic weights. The devices are arranged in multiple crossbar
arrays, creating an artificial neural network where all matrix multiplications
are performed in-place in an analog manner. This structure allows to run deep
learning models at reduced energy consumption.

## Awards and Media Mentions

* IBM Research blog: [Open-sourcing analog AI simulation]: <https://research.ibm.com/blog/analog-ai-for-efficient-computing>
* We are proud to share that the AIHWKIT and the companion cloud composer received the IEEE OPEN SOURCE SCIENCE [award] in 2023.
  <img width="817" alt="IEEE Award" src="https://github.com/IBM/aihwkit/assets/7916630/bd3347fe-49c0-4aa2-ba6e-455b0e2a91ce">

## Installation

### Installing from PyPI

The preferred way to install this package is by using the
[Python package index]:

```shell
pip install aihwkit
```

### Conda-based Installation
There is a conda package for aihwkit available in conda-forge.   It can be  installed in a conda environment running on a Linux or WSL in a Windows system.  

* CPU

  ```shell
  conda install -c conda-forge aihwkit
  ```

* GPU 

  ```shell
  conda install -c conda-forge aihwkit-gpu
  ```

If you encounter any issues during download or want to compile the package
for your environment, please take a look at the [advanced installation] guide.
That section describes the additional libraries and tools required for
compiling the sources using a build system based on `cmake`.

### Docker Installation 

For GPU support, you can also build a docker container following the [CUDA Dockerfile instructions].
You can then run a GPU enabled docker container using the follwing command from your peoject dircetory

```shell
docker run --rm -it --gpus all -v $(pwd):$HOME --name aihwkit aihwkit:cuda bash
```

## Running on AMD GPUs (ROCm/HIP)

The `RPUCuda` backend is not limited to NVIDIA hardware: the analog tile
simulator can also be built for AMD GPUs through ROCm/HIP. The port adds an
optional `USE_HIP` build that compiles the existing CUDA-spelled device sources
against HIP, hipBLAS, hipRAND and hipCUB via a single compatibility header, so
the simulator kernels (including the stochastic pulse trains of the analog
update) run natively on AMD GPUs. The CUDA path is untouched and both builds are
mutually exclusive.

From Python nothing changes: analog tiles are moved to the GPU with the usual
`.cuda()` calls, and `aihwkit.simulator.rpu_base.cuda.is_compiled()` reports the
GPU build as usual.

### Prebuilt ROCm wheels

Wheels for AMD GPUs are published on the [AMD-Ecosystem/aihwkit releases] page
for Linux and Windows (x86-64). A release carries one set of wheels for each
ROCm minor version it supports, one wheel per Python version and platform, and
its release notes give the exact install commands for each ROCm version. The
wheel version names the ROCm release and the revision of the build, as in
`<version>+rocm<X.Y>.amd<revision>`. Each wheel contains GPU code for every AMD
GPU that its ROCm release supports and takes the ROCm libraries from the ROCm
Python packages instead of bundling them.

A wheel requires exactly the PyTorch build it was compiled against, which the
release notes name. Install that PyTorch first, from the ROCm package index,
with the `device-gfx<target>` extra for the `gfx` target of your GPU (for
example `torch[device-gfx90a]`). The extra installs PyTorch's own GPU code for
that target; without it PyTorch imports, but every GPU operation fails with
`hipErrorInvalidKernelFile`. The aihwkit wheel cannot request the extra itself,
since it depends on the GPU. Then install the aihwkit wheel for your Python
version and platform by its URL, with the ROCm package index as an extra index
so that pip finds the ROCm Python packages; a plain `pip install aihwkit`
resolves to the CPU package on PyPI.

On Linux, the ROCm build of PyTorch also needs the system OpenMP runtime
(`libgomp1` on Debian and Ubuntu, `libgomp` on RHEL and its derivatives);
without it `import torch` fails with `libgomp.so.1: cannot open shared object
file`.

### Building from source

This work is proposed upstream in [aihwkit PR #770] and is maintained by AMD in
a separate fork, [AMD-Ecosystem/aihwkit], where the ROCm build of aihwkit 1.2 is
on the `release/1.2.0.amd0` branch:

```shell
git clone -b release/1.2.0.amd0 https://github.com/AMD-Ecosystem/aihwkit.git
cd aihwkit
python setup.py build_ext --inplace -j16 \
    -DUSE_HIP=ON -DUSE_CUDA=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx90a \
    -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
```

Set `-DCMAKE_HIP_ARCHITECTURES` to the `gfx` target of your card, which you can
look up with:

```shell
rocminfo | grep -m1 -o 'gfx[0-9a-f]*'
```

Depending on the environment you may also need `-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++`,
`-DCMAKE_PREFIX_PATH` pointing at both the `torch` cmake directory and `/opt/rocm`,
and `-DRPU_CXX_STANDARD=20` for recent PyTorch headers.

On Windows, ROCm comes from the ROCm Python packages, and the ROCm package index
has Windows builds of PyTorch for Python 3.11 to 3.14. The build also needs
Visual Studio 2022 or its Build Tools, installed with the "Desktop development
with C++" workload (which brings the MSVC x64/x86 build tools and a Windows
SDK), and Git for Windows for the clone. scikit-build 0.18 does not recognize
the Visual Studio 2026 compiler, so the build fails from a Visual Studio 2026
prompt.

In an x64 Native Tools Command Prompt for VS 2022, activate a virtual
environment with one of those Python versions, install PyTorch with the
`device-gfx<target>` extra for your GPU, the ROCm SDK and the build tools, then
build in the `aihwkit` checkout cloned above, with the SDK's `clang-cl` as the C,
C++ and HIP compiler and the SDK's OpenBLAS:

```bat
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1151]" "rocm[libraries,devel]"
pip install setuptools wheel "scikit-build>=0.18.1,<0.19" pybind11 cmake ninja mypy
for /f "delims=" %i in ('python -m rocm_sdk path --root') do set ROCM=%i
for /f "delims=" %i in ('python -c "import torch; print(torch.utils.cmake_prefix_path)"') do set TORCH_CMAKE=%i
python setup.py build_ext --inplace -j16 ^
    -DUSE_HIP=ON -DUSE_CUDA=OFF ^
    -DCMAKE_HIP_ARCHITECTURES=gfx1151 ^
    "-DCMAKE_C_COMPILER=%ROCM%/lib/llvm/bin/clang-cl.exe" ^
    "-DCMAKE_CXX_COMPILER=%ROCM%/lib/llvm/bin/clang-cl.exe" ^
    "-DCMAKE_HIP_COMPILER=%ROCM%/lib/llvm/bin/clang-cl.exe" ^
    "-DROCM_PATH=%ROCM%" ^
    "-DCMAKE_PREFIX_PATH=%TORCH_CMAKE%;%ROCM%;%ROCM%/lib/cmake" ^
    -DRPU_BLAS=OpenBLAS ^
    "-DOpenBLAS_INCLUDE_DIR=%ROCM%/lib/host-math/include/openblas" ^
    "-DOpenBLAS_LIB=%ROCM%/lib/host-math/lib/rocm-openblas.lib"
```

Replace both occurrences of `gfx1151` with the `gfx` target of your card, which
`hipInfo | findstr gcnArchName` shows. `hipInfo` comes with the `rocm` package,
so if you do not know the target yet, install `rocm` alone from the same index
first.

The ROCm build has been validated against the CPU tiles on these GPUs:

| GPU              | Architecture                | OS      | Tested                                               |
| ---------------- | --------------------------- | ------- | ---------------------------------------------------- |
| Instinct MI250X  | `gfx90a` (CDNA2, wave64)    | Linux   | source build, release wheels for Python 3.11 to 3.14 |
| Radeon Pro W7800 | `gfx1100` (RDNA3, wave32)   | Linux   | source build, release wheels for Python 3.11 to 3.14 |
| Radeon 8060S     | `gfx1151` (RDNA3.5, wave32) | Windows | source build, a locally built wheel for Python 3.12  |

Each source build and each Linux release wheel gave the same results with
these test files:

| Test files                                                           | Passed                 | Skipped |
| -------------------------------------------------------------------- | ---------------------- | ------- |
| `test_specific_tiles`, `test_simulator_tiles`, `test_bindings_tiles` | 577                    | 60      |
| `test_torch_tiles`, `test_inference_tiles`                           | 406                    | 55      |
| `test_layers_linear`, `test_layers_convolution`                      | 566                    | 216     |
| `test_analog_ctx`                                                    | 179, plus 127 subtests | 29      |

The Linux release wheels were installed following the steps above in fresh
environments on a test system with no ROCm installation (AlmaLinux 8.10). On
Windows, the wheel was built from the same source for Python 3.12 with GPU
code for `gfx1151` only; installed in a fresh environment, it passed
`test_specific_tiles` and trained an analog layer on the GPU.

On an Instinct MI300X (`gfx942`), the Python 3.11 release wheel was also
installed on a minimal AlmaLinux 8.10 system and the Python 3.12 release wheel
on a minimal Ubuntu 24.04 system, each with the GPU driver and the system OpenMP
runtime but no ROCm installation. Both took the ROCm libraries from the ROCm
Python packages and trained an analog layer on the GPU, which was the only check
run there.

Wave32 (RDNA) and wave64 (CDNA) devices produce the same pulse stream as the
CUDA build, as the warp-level primitives used by the bit line maker are mapped
to width-32 logical warp operations.

## Authors

IBM Research has developed IBM Analog Hardware Acceleration Kit,
with Malte Rasch, Diego Moreda, Fabio Carta, Julian Büchel, Corey Lammie, Charles Mackin, Kim Tran, Tayfun Gokmen, Manuel Le Gallo-Bourdeau, and Kaoutar El Maghraoui
as the initial core authors, along with many [contributors].

You can contact us by opening a new issue in the repository or alternatively
at the ``aihwkit@us.ibm.com`` email address.

## License

This project is licensed under [MIT License].

[MIT License 2.0]: LICENSE.txt
[Python package index]: https://pypi.org/project/aihwkit
[`PyTorch`]: https://pytorch.org/

[`examples/`]: examples/
[`notebooks/`]: notebooks/
[documentation]: https://aihwkit.readthedocs.io/
[contributors]: https://github.com/IBM/aihwkit/graphs/contributors
[advanced installation]: https://aihwkit.readthedocs.io/en/latest/advanced_install.html

[von Neumann bottleneck]: https://en.wikipedia.org/wiki/Von_Neumann_architecture#Von_Neumann_bottleneck
[phase-change memory]: https://en.wikipedia.org/wiki/Phase-change_memory
[resistive random-access memory]: https://en.wikipedia.org/wiki/Resistive_random-access_memory
[Flash memory]: https://en.wikipedia.org/wiki/Flash_memory
[Kirchhoff’s circuits laws]: https://en.wikipedia.org/wiki/Kirchhoff%27s_circuit_laws
[online demo]: https://aihw-composer.draco.res.ibm.com/analog-ai
[AIHW Composer]: https://aihw-composer.draco.res.ibm.com
[award]: https://conferences.computer.org/services/2023/awards/
[CUDA Dockerfile instructions]: https://github.com/IBM/aihwkit/blob/master/docs/source/advanced_install.rst#cuda-enabled-docker-image
[aihwkit PR #770]: https://github.com/IBM/aihwkit/pull/770
[AMD-Ecosystem/aihwkit]: https://github.com/AMD-Ecosystem/aihwkit
[AMD-Ecosystem/aihwkit releases]: https://github.com/AMD-Ecosystem/aihwkit/releases
