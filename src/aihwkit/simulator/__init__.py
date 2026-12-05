# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""RPU simulator bindings."""

# This import is required in order to load the `torch` shared libraries, which
# the simulator shared library is linked against.
import torch

if torch.version.hip:
    # A ROCm build of the simulator links the HIP runtime, hipBLAS, hipRAND and
    # OpenBLAS from the ROCm Python packages. Load them from there before the
    # extension, so that it needs neither a system ROCm nor a library search path.
    try:
        import rocm_sdk  # pylint: disable=import-error
    except ImportError:
        pass
    else:
        rocm_sdk.preload_libraries("amdhip64", "hipblas", "hiprand", "rocm-openblas")
