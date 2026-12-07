# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Setup.py for `aihwkit`."""

import glob
import os
import re
import shlex
import sys
from importlib import metadata
from typing import Any, Dict, List, Tuple

from setuptools import find_packages
from skbuild import setup
from skbuild.command.egg_info import egg_info

INSTALL_REQUIRES = [
    "torch{}".format(os.getenv("TORCH_VERSION_SPECIFIER", ">=1.9")),
    "torchvision",
    "scipy",
    "requests>=2.25,<3",
    "numpy>=1.22",
    "protobuf>=4.21.6",
]

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.join(ROOT_DIR, "src", "aihwkit")
ROCM_BUILD_FILE = os.path.join(PACKAGE_DIR, "_rocm_build.txt")


def get_rocm_revision() -> int:
    """Get the revision of the ROCm packages, which the package also reads."""
    namespace: Dict[str, Any] = {}
    with open(os.path.join(PACKAGE_DIR, "_rocm_revision.py"), encoding="utf-8") as revision_file:
        exec(revision_file.read(), namespace)  # pylint: disable=exec-used
    return namespace["REVISION"]


def get_cmake_defines() -> Dict[str, str]:
    """Get the ``-D<name>=`` (or ``-D<name>:<type>=``) CMake arguments in the order
    scikit-build passes them to CMake, where the last one wins: ``CMAKE_ARGS``, the
    command line, then ``SKBUILD_CONFIGURE_OPTIONS`` if set, else ``CMAKE_ARGS`` again."""
    env_args = os.getenv("CMAKE_ARGS", "")
    late_args = os.getenv("SKBUILD_CONFIGURE_OPTIONS", env_args)
    defines = {}
    for arg in env_args.split() + sys.argv + shlex.split(late_args):
        match = re.match(r"-D(\w+)(:\w+)?=(.*)", arg)
        if match:
            defines[match.group(1)] = match.group(3)
    return defines


# Read before scikit-build removes the CMake arguments from sys.argv.
CMAKE_DEFINES = get_cmake_defines()


def is_hip_build() -> bool:
    """Whether ``USE_HIP`` is on, from ``-DUSE_HIP=`` if given, else the environment."""
    value = CMAKE_DEFINES.get("USE_HIP", os.getenv("USE_HIP", ""))
    return value.upper() in ("ON", "1", "TRUE", "YES", "Y")


HIP_BUILD = is_hip_build()


def get_rocm_path() -> str:
    """Get the ROCm root as CMake finds it: ``-DROCM_PATH=``, else ``$ROCM_PATH``,
    else ``/opt/rocm``."""
    return CMAKE_DEFINES.get("ROCM_PATH") or os.getenv("ROCM_PATH") or "/opt/rocm"


def get_rocm_version() -> Tuple[str, bool]:
    """Get the ``<major>.<minor>`` of the ROCm the build uses, and whether it
    comes from the ROCm Python packages (else from the ROCm root CMake uses)."""
    try:
        version = metadata.version("rocm")
        from_packages = True
    except metadata.PackageNotFoundError:
        version_path = os.path.join(get_rocm_path(), ".info", "version")
        try:
            with open(version_path, encoding="utf-8") as version_file:
                version = version_file.read().strip()
        except OSError as error:
            raise RuntimeError(
                f"Cannot find the ROCm version: no rocm Python package and no {version_path}"
            ) from error
        from_packages = False
    match = re.match(r"(\d+)\.(\d+)", version)
    if not match:
        raise RuntimeError(f"Cannot parse the ROCm version {version!r}")
    return f"{match.group(1)}.{match.group(2)}", from_packages


def get_version() -> str:
    """Get the package version, with a ``+cu<AIHWKIT_CUDA_VERSION>`` label if that is
    set, or a ``+rocm<major>.<minor>.amd<revision>`` label for a HIP build."""
    version_path = os.path.join(PACKAGE_DIR, "VERSION.txt")
    with open(version_path, encoding="utf-8") as version_file:
        version = version_file.read().strip()

    cuda_version = os.getenv("AIHWKIT_CUDA_VERSION")
    if cuda_version and HIP_BUILD:
        raise ValueError("AIHWKIT_CUDA_VERSION is set for a HIP build")
    if cuda_version:
        version = f"{version}+cu{cuda_version}"
    elif HIP_BUILD:
        version = f"{version}+rocm{get_rocm_version()[0]}.amd{get_rocm_revision()}"

    return version


def update_rocm_build_file() -> None:
    """Record the ROCm ``<major>.<minor>`` of a HIP build in the package, which
    appends the same version label at runtime. Any other build removes it, and
    the copies an earlier build left in scikit-build's directory, which would
    otherwise be packaged."""
    if HIP_BUILD:
        with open(ROCM_BUILD_FILE, "w", encoding="utf-8") as rocm_build_file:
            rocm_build_file.write(get_rocm_version()[0] + "\n")
        return
    pattern = os.path.join(ROOT_DIR, "_skbuild", "**", "aihwkit", "_rocm_build.txt")
    for path in [ROCM_BUILD_FILE] + glob.glob(pattern, recursive=True):
        if os.path.exists(path):
            os.remove(path)


def get_install_requires(requires: List[str]) -> List[str]:
    """Apply ``TORCH_VERSION_SPECIFIER``, if set, to the torch requirement.

    A HIP build requires by default exactly the torch it was built against, whose
    HIP runtime it shares, and, when it was built against the ROCm Python
    packages, those packages of the same ROCm release, which provide the
    libraries it links.
    """
    torch_specifier = os.getenv("TORCH_VERSION_SPECIFIER")
    if HIP_BUILD:
        if not torch_specifier:
            torch_specifier = "==" + metadata.version("torch")
        rocm_version, from_packages = get_rocm_version()
        if from_packages:
            major, minor = rocm_version.split(".")
            requires = requires + [f"rocm[libraries]>={major}.{minor},<{major}.{int(minor) + 1}"]
    if torch_specifier:
        requires = [
            f"torch{torch_specifier}" if re.split(r"[\s<>=!~;\[]", req, 1)[0] == "torch" else req
            for req in requires
        ]
    return requires


class AihwkitEggInfo(egg_info):
    """egg_info that applies the build's version label and requirements.

    pyproject.toml reads the version from VERSION.txt and lists the dependencies,
    which replaces the ``version`` and ``install_requires`` passed to ``setup()``,
    and scikit-build replaces any ``distclass``. Apply them here instead, before
    the metadata is written and the wheel is named. Only the ROCm version label
    is applied: the CUDA wheels are uploaded to PyPI, which refuses local version
    labels.
    """

    def finalize_options(self, *args: Any, **kwargs: Any) -> None:
        dist = self.distribution
        if HIP_BUILD:
            dist.metadata.version = get_version()
        requires = get_install_requires(list(dist.install_requires))
        if requires != dist.install_requires:
            # Assigning marks Requires-Dist dynamic, so only do it on a change.
            dist.install_requires = requires
            dist.metadata.install_requires = requires
        super().finalize_options(*args, **kwargs)


def get_long_description() -> str:
    """Get the package long description."""
    readme_path = os.path.join(os.path.dirname(__file__), "README.md")
    with open(readme_path, encoding="utf-8") as readme_file:
        return readme_file.read().strip()


update_rocm_build_file()

setup(
    cmdclass={"egg_info": AihwkitEggInfo},
    name="aihwkit",
    version=get_version(),
    description="IBM Analog Hardware Acceleration Kit",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/IBM/aihwkit",
    author="IBM Research",
    author_email="aihwkit@us.ibm.com",
    license="MIT",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Environment :: Console",
        "Environment :: GPU :: NVIDIA CUDA",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3 :: Only",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Typing :: Typed",
    ],
    keywords=[
        "ai",
        "analog",
        "rpu",
        "torch",
        "memristor",
        "pcm",
        "reram",
        "crossbar",
        "in-memory",
        "nvm",
        "non-von-neumann",
        "non-volatile memory",
        "phase-change material",
    ],
    package_dir={"": "src"},
    packages=find_packages("src"),
    package_data={"aihwkit": ["VERSION.txt", "_rocm_build.txt"]},
    install_requires=INSTALL_REQUIRES,
    python_requires=">=3.7",
    zip_safe=False,
    extras_require={
        "visualization": ["matplotlib>=3.0"],
        "fitting": ["lmfit"],
        "bert": ["transformers", "evaluate", "datasets", "wandb", "tensorboard"],
    },
)
