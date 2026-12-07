# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Package version string."""

import os

from ._rocm_revision import REVISION

VERSION_FILE = os.path.join(os.path.dirname(__file__), "VERSION.txt")
with open(VERSION_FILE, encoding="utf-8") as version_file:
    __version__ = version_file.read().strip()

# Written by a ROCm build: the <major>.<minor> of the ROCm it was built with.
ROCM_BUILD_FILE = os.path.join(os.path.dirname(__file__), "_rocm_build.txt")
if os.path.exists(ROCM_BUILD_FILE):
    with open(ROCM_BUILD_FILE, encoding="utf-8") as rocm_build_file:
        __version__ = f"{__version__}+rocm{rocm_build_file.read().strip()}.amd{REVISION}"
