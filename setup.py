# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Setup.py for `aihwkit`."""

import os
import re
from importlib import metadata
from typing import Any, List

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


def get_version() -> str:
    """Get the package version, with a ``+cu<AIHWKIT_CUDA_VERSION>`` or
    ``+rocm<AIHWKIT_ROCM_VERSION>`` label if one of them is set."""
    version_path = os.path.join(os.path.dirname(__file__), "src", "aihwkit", "VERSION.txt")
    with open(version_path, encoding="utf-8") as version_file:
        version = version_file.read().strip()

    cuda_version = os.getenv("AIHWKIT_CUDA_VERSION")
    rocm_version = os.getenv("AIHWKIT_ROCM_VERSION")
    if cuda_version and rocm_version:
        raise ValueError("Set only one of AIHWKIT_CUDA_VERSION and AIHWKIT_ROCM_VERSION")
    if cuda_version:
        version = f"{version}+cu{cuda_version}"
    elif rocm_version:
        version = f"{version}+rocm{rocm_version}"

    return version


def get_install_requires(requires: List[str]) -> List[str]:
    """Apply ``TORCH_VERSION_SPECIFIER``, if set, to the torch requirement.

    A ROCm build (``AIHWKIT_ROCM_VERSION``) requires by default exactly the torch
    it was built against, whose HIP runtime it shares, and the ROCm Python
    packages of the same ROCm release, which provide the libraries it links.
    """
    torch_specifier = os.getenv("TORCH_VERSION_SPECIFIER")
    rocm_version = os.getenv("AIHWKIT_ROCM_VERSION")
    if rocm_version:
        if not torch_specifier:
            torch_specifier = "==" + metadata.version("torch")
        major, minor = rocm_version.split(".")[:2]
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
        if os.getenv("AIHWKIT_ROCM_VERSION"):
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
    package_data={"aihwkit": ["VERSION.txt"]},
    install_requires=INSTALL_REQUIRES,
    python_requires=">=3.7",
    zip_safe=False,
    extras_require={
        "visualization": ["matplotlib>=3.0"],
        "fitting": ["lmfit"],
        "bert": ["transformers", "evaluate", "datasets", "wandb", "tensorboard"],
    },
)
